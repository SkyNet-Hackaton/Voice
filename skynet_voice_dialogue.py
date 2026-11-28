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
    "два устройства": "двух устройствах", "все устройства": "всех устройствах",
}
SYMPTOMS = {
    "нет доступа в интернет": "не работает интернет",
    "нестабильное соединение": "пропадает связь",
}
STOCK_LINES = {
    "Здравствуйте! Вы позвонили в SkyNet. Чем могу помочь?": "Здравствуйте, это Скайнет. Чем помочь?",
    "На каких устройствах наблюдается проблема?": "На каких устройствах это происходит? Например, на телефоне или ноутбуке.",
    "Платёж уже отображается в личном кабинете?": "Вы уже видите платёж в личном кабинете?",
    "По какому адресу нужно подключить интернет?": "Подскажите улицу и номер дома.",
    "По какому адресу возникает проблема?": "По какому адресу пропала связь?",
    "Какого результата вы ждёте от специалиста?": "Что вам нужно в первую очередь?",
    "Не буду создавать обращение без вашего согласия. Что нужно поправить?":
        "Что поправить? Я перескажу ещё раз.",
    "Спасибо за обращение. До свидания.": "Спасибо, что позвонили. До свидания.",
}
CONFIRM_PREFIX = "Правильно понимаю: "
CONFIRM_QUESTION = "Передать это обращение специалисту?"
WIFI_ADVICE = "Если ноутбук или телефон подключён по вай-фаю, выключите вай-фай и включите снова. Затем попробуйте открыть сайт."
ROUTER_ADVICE = "Если на роутере горит индикатор питания, попробуйте перезапустить его. Я подожду, пока вы проверите связь."
HELP_QUESTION = " Этого достаточно, чтобы решить ваш вопрос?"
WAIT_REQUESTS = frozenset({"секунду", "одну секунду", "минуту", "минутку", "подождите", "секундочку",
                           "один момент", "сейчас проверю", "щас проверю", "дайте минуту", "можно минуту",
                           "можно минуту?", "подождите пожалуйста"})


def speech_words(text):
    return " ".join(re.sub(r"[,.!…]+", " ", text.casefold().replace("ё", "е")).split())


def confirmation_text(text):
    # Match the entire reply to preserve corrections, refusals and questions.
    return "Да" if speech_words(text) in SPOKEN_CONSENT else text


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
            return "Сейчас переведу вас в техподдержку."
        return "Сейчас соединю вас со специалистом."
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
    if not separator or (followup != CONFIRM_QUESTION and not followup.startswith("Осталось уточнить: ")):
        return text
    natural = technical_summary(summary)
    if natural:
        question = followup.removesuffix(CONFIRM_QUESTION) + "Передать это в техподдержку?"
        lead = "Поняла. " if troubleshooting_failed else ""
        return f"{lead}{natural} {question}"
    if summary == "разговор с сотрудником" and followup == CONFIRM_QUESTION:
        return "Соединить вас с оператором?"
    return text
