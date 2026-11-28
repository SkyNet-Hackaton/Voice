"""Intonation for the fixed yes/no prompts in SkyNet's ru_f1 voice."""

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


def shape_question(samples, rate, nucleus):
    """Move the pitch peak onto the accented syllable, preserving duration."""
    import numpy as np
    import parselmouth
    from parselmouth.praat import call

    sound = parselmouth.Sound(samples, sampling_frequency=rate)
    if nucleus + 0.25 > sound.duration:
        return samples
    manipulation = call(sound, "To Manipulation", 0.01, 120, 500)
    original = call(manipulation, "Extract pitch tier")
    count = call(original, "Get number of points")
    points = [(call(original, "Get time from index", index), call(original, "Get value at index", index))
              for index in range(1, count + 1)]
    lead = [frequency for instant, frequency in points if nucleus - 0.35 <= instant < nucleus - 0.10]
    accent = [frequency for instant, frequency in points if abs(instant - nucleus) <= 0.065]
    if len(lead) < 3 or len(accent) < 3:
        return samples

    base = float(np.median(lead))
    tier = call("Create PitchTier", "SkyNet", sound.xmin, sound.xmax)
    for instant, original_frequency in points:
        delta = instant - nucleus
        frequency = original_frequency
        if delta >= -0.20:
            # A rise on the nucleus and a lower register across the rest of the question.
            ratio = np.interp(delta, [-0.20, -0.09, 0.025, 0.10, 0.22], [1.0, 0.94, 1.31, 1.12, 0.87])
            target = base * ratio
            weight = min(0.86, (delta + 0.20) * 9)
            if delta > 0.22:
                weight = 0.66
                target = min(target, original_frequency)
            frequency = original_frequency + weight * (target - original_frequency)
        call(tier, "Add point", instant, frequency)
    call([tier, manipulation], "Replace pitch tier")
    adjusted = call(manipulation, "Get resynthesis (overlap-add)").values[0]
    if adjusted.size != samples.size or not np.isfinite(adjusted).all():
        return samples
    return adjusted
