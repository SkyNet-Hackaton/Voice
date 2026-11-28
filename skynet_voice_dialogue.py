"""Render Core's dialogs in spoken Russian."""

import re


SPOKEN_CONSENT = frozenset({
    "передай", "передайте", "передавайте",
    "да передай", "давай передай",
    "передай пожалуйста",
    "давай передавайте",
    "передай в техподдержку",
    "передайте в техподдержку",
    "да передай в техподдержку",
    "да передавайте в техподдержку",
    "давай", "переводи", "соединяй",
    "да переводи", "да соединяй",
    "да все верно передавайте",
    "да давайте", "давайте", "да конечно", "да хорошо", "да пожалуйста",
    "да можно", "да подтверждаю", "да я согласен", "да я согласна",
    "да переводите", "да переведите", "да соединяйте", "да соедините",
    "да оформляйте", "да оформите", "переведите пожалуйста", "соедините пожалуйста",
    "передайте пожалуйста", "передавайте пожалуйста",
})
DEVICE_CASES = {
    "телефон": "телефоне", "ноутбук": "ноутбуке", "компьютер": "компьютере",
    "планшет": "планшете", "телевизор": "телевизоре",
    "два устройства": "двух устройствах", "оба устройства": "обоих устройствах",
    "все устройства": "всех устройствах",
}
BRIEF_LABELS = {
    "оплата": "вопрос по оплате",
    "подключение": "вопрос о подключении",
    "оборудование": "вопрос об оборудовании",
    "коммерческое предложение": "коммерческое предложение",
    "другой вопрос": "другой вопрос",
}
SYMPTOMS = {
    "нет доступа в интернет": "не работает интернет",
    "нестабильное соединение": "пропадает связь",
}
PHONE_GREETING = "Здравствуйте, это Скайнет. Чем вам помочь?"
SUPPORT_HANDOFF = "Сейчас переведу вас в техподдержку."
SPECIALIST_HANDOFF = "Сейчас соединю вас со специалистом."
FREQUENT_PHONE_LINES = (PHONE_GREETING, SUPPORT_HANDOFF, SPECIALIST_HANDOFF)
STOCK_LINES = {
    "Здравствуйте! Вы позвонили в SkyNet. Чем могу помочь?": PHONE_GREETING,
    "На каких устройствах наблюдается проблема?": "На каких устройствах это происходит? Например, на телефоне или ноутбуке.",
    "Платёж уже отображается в личном кабинете?": "Вы уже видите платёж в личном кабинете?",
    "По какому адресу нужно подключить интернет?": "Подскажите улицу и номер дома.",
    "По какому адресу возникает проблема?": "По какому адресу пропала связь?",
    "Какого результата вы ждёте от специалиста?": "Что вам нужно в первую очередь?",
    "Не буду создавать обращение без вашего согласия. Что нужно поправить?":
        "Хорошо, обращение пока не создаю. Что нужно изменить?",
    "Спасибо за обращение. До свидания.": "Спасибо, что позвонили. До свидания.",
}
CONFIRM_PREFIX = "Правильно понимаю: "
CONFIRM_QUESTION = "Передать это обращение специалисту?"
DIAGNOSTIC_FAILED = "Удалённая диагностика не помогла. "
WIFI_ADVICE = "Если ноутбук или телефон подключён по вай-фаю, выключите вай-фай и включите снова. Затем попробуйте открыть сайт."
ROUTER_ADVICE = "Если на роутере горит индикатор питания, попробуйте перезапустить его. Я подожду, пока вы проверите связь."
HELP_QUESTION = " Этого достаточно, чтобы решить ваш вопрос?"
WAIT_REQUESTS = frozenset({"секунду", "одну секунду", "минуту", "минутку", "подождите", "секундочку",
                           "один момент", "сейчас проверю", "щас проверю", "дайте минуту", "можно минуту",
                           "можно минуту?", "подождите пожалуйста"})
# A caller who walks to the router says more than one word ("Секунду,
# проверяю"). Match the wait intent, but not an unrelated "минуту назад".
WAIT_PATTERN = re.compile(
    r"^(?:(?:дайте|можно)\s+)?(?:одну\s+)?(?:секунду|секундочку|минуту|минутку|момент)\b"
    r"(?:\s*,?\s*(?:пожалуйста|проверю|проверяю|подожду|сейчас проверю))?$"
    r"|^подождите\b"
    r"|^(?:сейчас|щас)\s+проверю\b"
)


def speech_words(text):
    return " ".join(re.sub(r"[,.!…]+", " ", text.casefold().replace("ё", "е")).split())


def is_wait_request(text):
    words = speech_words(text)
    return words in WAIT_REQUESTS or bool(WAIT_PATTERN.match(words))


# Spoken consent is often prefixed by a particle ("и да", "ну да") or repeated
# ("да, да"). Exact matching alone sent a clear "Да" into Core's
# "Что нужно поправить?" branch, so allow any combination of consent words and
# harmless particles — but never when a negation is present.
_CONSENT_WORDS = frozenset({
    "да", "верно", "правильно", "подтверждаю", "согласен", "согласна",
    "ага", "угу", "конечно", "именно", "точно",
    "передай", "передайте", "переводи", "переводите",
    "соедини", "соедините", "оформляй", "оформляйте", "давай", "давайте",
})
_CONSENT_PARTICLES = frozenset({"и", "ну", "э", "эм", "мм", "все", "пожалуйста", "же", "вот",
                                "спасибо", "благодарю"})
_NEGATIONS = frozenset({"нет", "не", "неверно", "неправильно", "нельзя", "ни"})


def is_spoken_consent(text):
    words = speech_words(text)
    if words in SPOKEN_CONSENT:
        return True
    tokens = words.split()
    if not tokens or any(token in _NEGATIONS for token in tokens):
        return False
    if not any(token in _CONSENT_WORDS for token in tokens):
        return False
    return all(token in _CONSENT_WORDS or token in _CONSENT_PARTICLES for token in tokens)


_CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
_REPEAT_REQUESTS = ("повтори", "еще раз", "не понял", "не поняла", "не расслышал", "не расслышала",
                    "что вы сказали", "простите", "громче")
_CONTRAST = frozenset({"но", "только", "кроме", "хотя", "однако", "вместо"})
# Words that mean the caller is changing the summary rather than answering it.
# Such replies must reach Core, which can edit the collected details.
_DETAIL_STEMS = ("телефон", "ноутбук", "компьютер", "планшет", "телевизор", "интернет",
                 "связ", "вай", "фай", "wifi", "роутер", "адрес", "улиц", "дом", "квартир",
                 "оплат", "платеж", "платёж", "счет", "счёт", "деньг", "карт", "поддержк",
                 "оборудован", "подключен", "кабел", "скорост", "сим")


def requests_repeat(text):
    words = speech_words(text)
    return any(marker in words for marker in _REPEAT_REQUESTS)


def is_unintelligible_answer(text):
    """True when STT returned Latin junk ("done.") for a Russian reply.

    Short answers are the fragile part of the channel: Whisper sometimes emits
    a Latin word or an empty-looking token instead of «Да». Such a string is
    neither consent nor refusal, so it must not be forwarded to Core.
    """
    return bool(text.strip()) and not _CYRILLIC.search(text)


def confirmation_verdict(text):
    """Classify a spoken answer to the summary: consent, answer, or re-ask.

    The microphone also hears the tail of our own prompt, so a clear «Да» can
    arrive as «листу, да» or «и да». Consent is accepted only when the words
    really are consent; a refusal or a correction goes to Core; everything
    unclear is re-asked with the same summary instead of Core's generic
    "Что нужно поправить?" branch.
    """
    if not text.strip():
        return "reask"
    if "?" in text:
        return "answer"
    if is_spoken_consent(text):
        return "consent"
    if requests_repeat(text):
        return "reask"
    words = speech_words(text).split()
    if any(token in _NEGATIONS or token in _CONTRAST for token in words):
        return "answer"
    if any(token.startswith(stem) for token in words for stem in _DETAIL_STEMS):
        return "answer"
    return "reask"


def confirmation_text(text):
    # Match the entire reply to preserve corrections, refusals and questions.
    return "Да" if is_spoken_consent(text) else text


def help_result_text(text):
    words = speech_words(text)
    if words in {"да помогло", "помогло", "да заработало", "заработало", "все заработало",
                 "интернет заработал", "спасибо заработало", "да теперь работает"}:
        return "Да"
    if words in {"нет не помогло", "не помогло", "нет не заработало", "не заработало", "все еще не работает",
                 "интернет все еще не работает", "интернет так и не заработал", "сайт не открылся",
                 "нет сайт не открывается", "нет все так же", "уже пробовал не помогло", "уже пробовала не помогло"}:
        return "Нет"
    return text


def troubleshoot_result_text(text):
    """Classify an answer to one diagnostic step without guessing.

    A qualified answer ("помогло, но снова пропало") goes to Core unchanged so
    it can re-ask instead of closing the issue on a partial result.
    """
    words = speech_words(text)
    if "но" in words.split() or "только" in words.split():
        return text
    if any(marker in words for marker in ("не помогло", "не получилось", "не заработало",
                                          "не сработало", "не изменилось", "так и не",
                                          "все еще не")):
        return "Нет"
    if words.strip(" .!") in {"нет", "нет спасибо"}:
        return "Нет"
    if any(marker in words for marker in ("помогло", "получилось", "заработало",
                                          "теперь работает", "все работает", "связь есть")):
        return "Да"
    if words.strip(" .!") in {"да", "ага", "угу", "конечно"}:
        return "Да"
    return text


def troubleshooting_reply(reply):
    return reply.state == "answer_followup" and reply.text.startswith((WIFI_ADVICE, ROUTER_ADVICE))


def technical_summary(summary):
    symptom, *parts = summary.split("; ")
    if symptom not in SYMPTOMS:
        return None
    where = ""
    details = []
    for part in parts:
        label, _, value = part.partition(" — ")
        if label == "на устройствах":
            devices = [device.strip() for device in value.split(",")]
            if not all(device in DEVICE_CASES for device in devices):
                return None
            words = [DEVICE_CASES[device] for device in devices]
            where = "На " + (", ".join(words[:-1]) + " и " if len(words) > 1 else "") + words[-1]
        elif label == "началось" and value:
            details.append("Так стало " + value)
        elif label == "адрес" and value:
            details.append("Адрес: " + value)
        elif label == "цель" and value == "восстановить связь перед встречей через час":
            details.append("Через час у вас встреча, и к ней нужна связь")
        elif part == "по вашим словам, платёж зачислен":
            details.append("Вы сказали, что платёж зачислен")
        else:
            return None
    opening = f"{where} {SYMPTOMS[symptom]}" if where else SYMPTOMS[symptom].capitalize()
    return ". ".join(sentence.rstrip(".!?") for sentence in (opening, *details)) + "."


def spoken_reply(reply, *, troubleshooting_failed=False):
    if reply.action == "handoff_ready":
        if reply.department == "support":
            return SUPPORT_HANDOFF
        return SPECIALIST_HANDOFF
    text = reply.text
    if reply.state == "answer_followup" and text.endswith(HELP_QUESTION):
        if troubleshooting_reply(reply):
            return text.removesuffix(HELP_QUESTION) + " Получилось открыть сайт?"
        return text.removesuffix(HELP_QUESTION) + " Этого достаточно?"
    if reply.state == "choose_priority" and text == "У вас несколько вопросов: техническая проблема, подключение. С какого начнём?":
        return "Поняла. С интернетом есть проблема, и ещё нужно подключение. С чего начнём?"
    if not reply.confirmation_id or not text.startswith(CONFIRM_PREFIX) or not text.endswith(CONFIRM_QUESTION):
        return STOCK_LINES.get(text, text)
    summary, separator, followup = text[len(CONFIRM_PREFIX):].partition("? ")
    failed_diagnostics = followup.startswith(DIAGNOSTIC_FAILED)
    if not separator or (followup != CONFIRM_QUESTION and not followup.startswith("Осталось уточнить: ") and not failed_diagnostics):
        return text
    natural = technical_summary(summary)
    if natural:
        question = followup.removesuffix(CONFIRM_QUESTION) + "Передать это в техподдержку?"
        lead = "Поняла. " if troubleshooting_failed or failed_diagnostics else ""
        return f"{lead}{natural} {question}"
    if summary == "разговор с сотрудником" and followup == CONFIRM_QUESTION:
        return "Соединить вас с оператором?"
    if summary in BRIEF_LABELS:
        # Do not read a long "Осталось уточнить" question twice; the card keeps
        # every detail and the specialist can clarify it after the handoff.
        brief = BRIEF_LABELS[summary]
        tail = "" if followup == CONFIRM_QUESTION else " Детали уточнит специалист."
        return f"Поняла. {brief[0].upper() + brief[1:]}. Передать специалисту?{tail}"
    return text
