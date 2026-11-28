# Голосовой модуль SkyNet

Voice принимает телефонный звук из Asterisk AudioSocket. Локальный Faster Whisper распознаёт русскую речь. Voice отправляет события в командный [Core Module](https://github.com/SkyNet-Hackaton/Core-Module) и локально озвучивает его ответы. Core ведёт диалог, создаёт карточку после подтверждения и выбирает отдел. Asterisk переводит тот же звонок.

Если клиент перебивает, Voice останавливает озвучку. После короткого шума, отголоска своего вопроса или пустого распознавания Voice продолжает слушать и ждёт ответа перед просьбой повторить. Перед переводом абонент слышит предупреждение в Voice или записанное объявление из Asterisk.

Когда Voice собирает детали, Silero VAD даёт абоненту до 1,6 секунды на паузу между частями ответа. Порог задаётся через `SKYNET_OPEN_QUESTION_ENDPOINT_MS`. Для короткого подтверждения используется обычный порог `SKYNET_ENDPOINT_MS` (400 мс по умолчанию). `SKYNET_OPEN_QUESTION_END_MS` ограничивает время тишины открытого ответа сверху (1660 мс по умолчанию).

## Подготовка

Понадобятся Python 3.12, Asterisk с `app_audiosocket`, `res_audiosocket`, `func_curl`, `func_uuid` и русский голос Silero. Для локального прогона на Windows вместо отдельной установки Asterisk используется Docker Desktop. Команды для PowerShell из корня репозитория:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"
New-Item -ItemType Directory -Force runtime/voices | Out-Null
Invoke-WebRequest -Uri 'https://models.silero.ai/models/tts/ru/v5_6_ru.pt?download=1' -OutFile runtime/voices/v5_6_ru.pt
```

Скачай зависимости и модели до работы со звонками. При запуске Voice загружает Whisper только из локального файла или кэша и сверяет SHA-256 модели Silero. Для отдельного хранилища задай `SKYNET_SILERO_MODEL` и `SKYNET_WHISPER_MODEL`. Модели и лицензии описаны в проектах [Silero](https://github.com/snakers4/silero-models) и [Faster Whisper](https://github.com/SYSTRAN/faster-whisper).

`--voice auto` проверяет локальный TeraTTSv2 `ru_f1`, затем Supertonic 3 `F2` и Silero `xenia`. Для TeraTTS подготовь [фиксированный выпуск](https://huggingface.co/TeraSpace/TeraTTSv2/tree/4c3bf2eb99c148cb657af10bd3bf717befb714c8) в `runtime/tera-assets` или задай `SKYNET_TERA_MODEL`. Нужны проверяемые `teratts*.py` из выпуска, `unicode_indexer.json`, четыре графа в `models/` без графа `sampler_teacher_8step.onnx`, словари `ruaccent/dictionary/` и файлы выбранного профиля в `styles/`. Установи `transformers` и `num2words` и добавь каталог выпуска в `PYTHONPATH`. Для Supertonic установи `supertonic==1.3.1` и подготовь [веса и профили](https://huggingface.co/supertone-oss-archive/supertonic-3/tree/aafc6e32416a594460b32413efc49d7fe4ce6d46) в `runtime/supertonic-3` или задай `SKYNET_SUPERTONIC_MODEL`. Синтез выполняется локально. Voice преобразует звук в 8 кГц для AudioSocket.

Для сдержанной озвучки `tera:ru_f1` установи `praat-parselmouth==0.4.7` в окружение Voice. Voice снижает высоту тона и чуть сужает её диапазон. В пяти стандартных вопросах «да/нет» сохраняет подъём на ударном слоге и спад после него. При повторе стандартного вопроса Voice использует готовое аудио.

## Подключение к командному Core

1. Запусти Core по его инструкции. Voice использует `POST /v1/voice/events`, включая `speech.interrupted`, `handoff.connected` и `handoff.failed`. При включённой авторизации Core передай в Voice ролевой `CORE_TOKEN_VOICE`.
2. Передай один случайный `SKYNET_VOICE_PBX_TOKEN` длиной от 32 символов в окружение Voice и Asterisk. Запусти Voice на том же сервере или укажи внутренние адреса прослушивания через `--audio-host` и `--pbx-host`. По умолчанию Voice слушает `127.0.0.1`.
3. Добавь [правила вызова](skynet_voice_pbx.conf) в Asterisk. Задай `SKYNET_VOICE_AUDIO=127.0.0.1:8771`, `SKYNET_VOICE_HTTP=http://127.0.0.1:8772` и `SKYNET_VOICE_TRANSFER_PROMPT` с локальным путём к объявлению на русском без расширения. В контексте `skynet-voice-operators` настрой `support`, `billing`, `sales`, `business` и `general`. Направь внутренний `700` в `skynet-voice-demo`. Карточка передаётся по `${SKYNET_VOICE_CARD}`. Подробную трассировку правил вызова отключи, чтобы токен из заголовка не попал в журнал.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 skynet_voice.py --core-url http://127.0.0.1:8000 --voice silero:xenia
```

Адрес Core должен быть локальным или внутренним IP. Voice обрабатывает звук в памяти и отправляет в Core распознанные реплики. Для реальной линии ограничь доступ к портам АТС и Voice внутри контура SkyNet.

## Голос TeraTTS в Linux Compose

Команды выполняются из корня Voice после подготовки `runtime/voice-linux/voice.env` и моделей распознавания. Скачивание требует клиент `hf` из `huggingface_hub`. Условия использования хранятся в файлах лицензий модели. Стандартный образ с подготовленной моделью Silero использует `xenia`.

```bash
hf download TeraSpace/TeraTTSv2 --revision 4c3bf2eb99c148cb657af10bd3bf717befb714c8 \
  --include 'LICENSE*' 'RUACCENT_NOTICE.txt' 'teratts*.py' 'unicode_indexer.json' \
  'models/duration_predictor.onnx' 'models/text_encoder.onnx' \
  'models/sampler_distilled_cfg3_8step.onnx' 'models/vocoder.onnx' \
  'ruaccent/dictionary/*' 'styles/ru_f1/*' --local-dir runtime/voice-linux/tera-assets
export SKYNET_INSTALL_TERA=1 SKYNET_VOICE_TTS=tera:ru_f1
docker compose --env-file runtime/voice-linux/voice.env -f compose.voice-linux.yaml build voice
```

Затем запусти Integration из той же оболочки. Его `start.sh` запускает уже собранный образ Voice. Явный профиль `tera:ru_f1` сообщит об ошибке запуска, если модель или зависимость отсутствует. Резервное объявление АТС использует отдельный локальный WAV.

## Локальная репетиция на Windows

Клонируй Core в `runtime/team-core`. Проверенная ревизия `e42504ebe08538c52fee1dd30e8cb5351e498c0a`. Для вымышленных реплик абонента включи русскую системную озвучку Windows.

```powershell
git clone https://github.com/SkyNet-Hackaton/Core-Module.git runtime/team-core
git -C runtime/team-core checkout --detach e42504ebe08538c52fee1dd30e8cb5351e498c0a
.\.venv\Scripts\python.exe -m pip install --target runtime/team-core-deps -r runtime/team-core/requirements.txt
docker pull ghcr.io/andrius/asterisk@sha256:d4aa1629e92b24e42c3b4555db8e3b2b54eca29e2c9ce7a56653d4257381e3c4
.\.venv\Scripts\python.exe -B -X utf8 -m unittest test_skynet_voice
.\.venv\Scripts\python.exe -B -X utf8 skynet_voice_rehearsal.py --only mic-noise spoken-consent barge
.\.venv\Scripts\python.exe -B -X utf8 skynet_voice_rehearsal.py --first-line
```

`--first-line` подключает тестовые сценарии проверки связи и поиска вымышленного адреса. Для ручного звонка распакуй портативный [MicroSIP Lite](https://www.microsip.org/downloads) в `runtime/skynet-live/phone`, запусти `skynet_voice_live.py` тем же Python и набери `700`. Скажи «Нет интернета на ноутбуке». После первого совета ответь «Нет, не помогло», дождись пересказа и скажи «Да, давайте». Перед ответом тестового оператора прозвучит сообщение о переводе.
