"""Add approved first-line answers to the isolated SkyNet demo Core."""

import re

from core.adapters import MockAI
from core.api import create_app
from core.config import ANSWERS
from core.internal import DemoInternalSystems
from skynet_voice_dialogue import ROUTER_ADVICE, WIFI_ADVICE


WI_FI_GUIDE = "https://support.microsoft.com/en-us/windows/experience/connectivity-networking/fix-wi-fi-connection-issues-in-windows"
TECHNICAL_ANSWERS = {
    "demo_reconnect_wifi": WIFI_ADVICE,
    "demo_check_router": ROUTER_ADVICE,
}
CONNECTION_ANSWERS = {
    "available": "По этому адресу можно подключить интернет.",
    "unavailable": "По этому адресу подключение сейчас недоступно.",
    "unknown": "В справочнике нет данных по этому адресу. Могу передать вопрос в отдел подключения.",
}
ANSWERS.update({key: {"category": "technical", "text": text, "source": WI_FI_GUIDE}
                for key, text in TECHNICAL_ANSWERS.items()})
ANSWERS.update({f"demo_address_{key}": {"category": "connection", "text": text, "source": "demo_internal_api"}
                for key, text in CONNECTION_ANSWERS.items()})


class DemoFirstLineAI(MockAI):
    def analyze(self, text, context, mode, allowed_actions):
        result = super().analyze(text, context, mode, allowed_actions)
        if "answer" not in allowed_actions:
            return result

        state = context["state"]
        if result.answer_id == "connection_info" and state in {"identify_intent", "collect"}:
            if set(result.intents) <= {"connection"} and context["active_category"] in {None, "connection"}:
                result.intents = ["connection"]
                result.confidence = result.action_confidence = 0.99
                result.action, result.answer_id = "collect", None
        if state not in {"identify_intent", "collect"}:
            return result

        pending = {key for key, issue in context["issues"].items() if issue["status"] == "pending"}
        topics = pending | set(result.intents)
        if topics == {"connection"} and context["pending_field"] == "address":
            address = next((fact.value for fact in result.facts if fact.key == "address"), "")
            if re.search(r"\d", address):
                status = DemoInternalSystems().availability(address)["availability"]
                result.action, result.answer_id = "answer", f"demo_address_{status}"
                result.source_ids = [result.answer_id]
        if topics == {"technical"} and result.action == "collect":
            facts = {key: fact["value"] for key, fact in context["issues"].get("technical", {}).get("facts", {}).items()}
            facts.update({fact.key: fact.value for fact in result.facts if fact.category == "technical"})
            already_helped = any(turn["speaker"] == "assistant" and turn["text"].startswith(tuple(TECHNICAL_ANSWERS.values()))
                                 for turn in context["history"])
            devices = facts.get("devices", "")
            if facts.get("symptom") and devices and devices != "неизвестно" and not already_helped:
                multiple = "," in devices or devices in {"два устройства", "все устройства"}
                result.action = "answer"
                result.answer_id = "demo_check_router" if multiple else "demo_reconnect_wifi"
                result.source_ids = [result.answer_id]
        return result


app = create_app(ai=DemoFirstLineAI())
