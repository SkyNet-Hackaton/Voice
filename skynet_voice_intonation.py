"""Pitch and question intonation for SkyNet's ru_f1 voice."""

from types import MappingProxyType

# Timing of the stressed vowel in each standalone, deterministic ru_f1 render.
QUESTION_ACCENTS = MappingProxyType({
    "Платёж уже виден в личном кабинете?": 0.85,
    "Получилось открыть сайт?": 0.43,
    "Соединить вас с техподдержкой?": 0.62,
    "Соединить вас с оператором?": 0.57,
    "Этого достаточно?": 0.78,
})


def split_question(text):
    for question in QUESTION_ACCENTS:
        if text == question:
            return "", question
        if text.endswith(" " + question):
            prefix = text[:-len(question)].rstrip()
            if prefix.endswith((".", "!", "?", "…")):
                return prefix, question
    return text, ""


def has_speech(samples):
    import numpy as np

    return bool(samples.size and np.isfinite(samples).all() and np.max(np.abs(samples)) >= 0.0001)


def shape_voice(samples, rate, nucleus=None):
    """Lower the speaking register and keep a modest peak on known questions."""
    import numpy as np
    import parselmouth
    from parselmouth.praat import call

    sound = parselmouth.Sound(samples, sampling_frequency=rate)
    manipulation = call(sound, "To Manipulation", 0.01, 120, 500)
    original = call(manipulation, "Extract pitch tier")
    count = call(original, "Get number of points")
    points = [(call(original, "Get time from index", index), call(original, "Get value at index", index))
              for index in range(1, count + 1)]
    if len(points) < 6:
        return samples
    median = float(np.median([frequency for _, frequency in points]))
    base = None
    if nucleus is not None and nucleus + 0.25 < sound.duration:
        lead = [frequency for instant, frequency in points if nucleus - 0.35 <= instant < nucleus - 0.10]
        accent = [frequency for instant, frequency in points if abs(instant - nucleus) <= 0.065]
        if len(lead) >= 3 and len(accent) >= 3:
            base = float(np.median(lead))
    register, excursion = (0.955, 0.94) if base is not None else (0.875, 0.88)
    tier = call("Create PitchTier", "SkyNet", sound.xmin, sound.xmax)
    for instant, original_frequency in points:
        frequency = original_frequency
        if base is not None and instant >= nucleus - 0.20:
            delta = instant - nucleus
            # A rise on the nucleus and a lower register across the rest of the question.
            ratio = np.interp(delta, [-0.20, -0.09, 0.025, 0.10, 0.22], [1.0, 0.94, 1.27, 1.10, 0.87])
            target = base * ratio
            weight = min(0.86, (delta + 0.20) * 9)
            if delta > 0.22:
                weight = 0.66
                target = min(target, original_frequency)
            frequency = original_frequency + weight * (target - original_frequency)
        # Keep the shift on yes/no questions smaller so their fall stays audible.
        neutral_frequency = register * median * (frequency / median) ** excursion
        call(tier, "Add point", instant, neutral_frequency)
    call([tier, manipulation], "Replace pitch tier")
    adjusted = call(manipulation, "Get resynthesis (overlap-add)").values[0]
    if adjusted.size != samples.size or not np.isfinite(adjusted).all():
        return samples
    return adjusted
