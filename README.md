# سرور گفتار به متن روی RunPod

سرور API برای تبدیل گفتار آلمانی به متن، با صفحهٔ تست در `/`. فقط برای تست و فقط با متن ساختگی؛ دادهٔ واقعی بیمار وارد آن نمی‌شود. هنوز به سایت `mt.a-sh.app` وصل نیست.

- **متن زنده:** Voxtral Mini 4B Realtime روی vLLM (پورت داخلی 8001).
- **متن دقیق پایان هر جمله:** Whisper large-v3 روی faster-whisper، همراه واژه‌نامه؛ همین مدل با اصلاح‌های شما آموزش می‌بیند.
- هیچ‌کدام روی رایانهٔ شما اجرا نمی‌شود. رایانه فقط پاد را روشن و خاموش می‌کند و صفحهٔ تست را نشان می‌دهد.

## راه‌اندازی: کارهایی که شما انجام می‌دهید

پاد را خودتان در RunPod **نسازید**؛ ابزار `podctl.py` آن را با تنظیم درست می‌سازد. کلیدها را فقط در فایل `control/.env` بنویسید، نه در چت.

### ۱. RunPod

1. در حساب RunPod مقداری اعتبار بگذارید.
2. **Storage → New Network Volume:** یک data center انتخاب کنید که RTX A6000، A40 یا L40S آزاد دارد؛ اندازه **۵۰ گیگابایت**. مرکز داده بعداً عوض نمی‌شود و پاد همیشه در همان‌جا ساخته می‌شود. اندازه را بعداً می‌شود زیاد کرد ولی کم نه. هزینه‌اش حدود ۳٫۵ تا ۴٫۵ دلار در ماه است، حتی وقتی پاد خاموش است.
3. شناسهٔ volume و نام مرکز داده (مثلاً `EU-RO-1`) را یادداشت کنید.
4. **Settings → API Keys:** یک کلید تازه بسازید که اجازهٔ خواندن و نوشتن Podها را دارد (Restricted کافی است).

### ۲. ساخت image در GitHub

image حدود ۱۰ گیگابایت است و GitHub آن را می‌سازد، نه رایانهٔ شما.

1. در GitHub یک repository **خصوصی** و خالی به نام `mt-speech-server` بسازید.
2. این دستورها را در پوشهٔ `speech_server` اجرا کنید (در دستور چهارم نام حساب خودتان را بگذارید):

```powershell
git init -b main
```
```powershell
git add .
```
```powershell
git commit -m "Speech server"
```
```powershell
git remote add origin https://github.com/NAME/mt-speech-server.git
```
```powershell
git push -u origin main
```

3. در تب **Actions** صبر کنید تا اجرای `image` سبز شود. در خلاصهٔ همان اجرا سطر `IMAGE=ghcr.io/…` نوشته شده است.
4. RunPod باید بتواند image را بردارد. ساده‌ترین راه: صفحهٔ package در GitHub → Package settings → **Change visibility → Public**. داخل image هیچ کلید یا داده‌ای نیست، فقط مدل‌اجراکن و کد همین پوشه. اگر نمی‌خواهید عمومی باشد، در RunPod یک registry credential برای `ghcr.io` بسازید و شناسه‌اش را در `REGISTRY_ID` بنویسید.

### ۳. تنظیم و روشن کردن

```powershell
python control/podctl.py init
```

فایل `control/.env` ساخته می‌شود. چهار مقدار `RUNPOD_API_KEY`، `NETWORK_VOLUME_ID`، `DATA_CENTER` و `IMAGE` را در آن پر کنید. این فایل در `.gitignore` است. سپس:

```powershell
python control/podctl.py panel
```

صفحهٔ <http://127.0.0.1:4290/> را باز کنید و «Server einschalten» را بزنید. بار اول بیشتر طول می‌کشد، چون image و حدود ۱۲ گیگابایت مدل دانلود می‌شود؛ مدل‌ها روی volume می‌مانند.

برای تست با گوشی، نشانی پاد (در نوار بالای پنل) را در گوشی باز کنید و مقدار `ADMIN_KEY` از `control/.env` را وارد کنید.

### ۴. یک بار کنترل کنید که خاموش شدن خودکار کار می‌کند

در RunPod مستند نشده که پاد با کلید خودش اجازهٔ خاموش کردن خودش را دارد. بار اول نیم ساعت کاری با سرور نکنید و ببینید پاد در RunPod متوقف می‌شود یا نه. اگر در پنل پیام «automatisches Abschalten klappt nicht» آمد: در RunPod یک Secret با کلیدی بسازید که اجازهٔ توقف پاد دارد، **نام** آن را در `STOP_SECRET` بنویسید و پاد موجود را حذف کنید تا پاد تازه با آن ساخته شود. در هر حال RunPod پس از `MAX_HOURS` (پیش‌فرض ۸ ساعت) خودش پاد را متوقف می‌کند؛ اگر آموزشی در آن لحظه در جریان باشد، قطع می‌شود.

## کار روزانه

| دستور | کار |
|---|---|
| `python control/podctl.py start` | روشن کردن؛ وقتی هر دو مدل آماده شد نشانی API را می‌نویسد |
| `python control/podctl.py stop` | خاموش کردن (Stop، هرگز Terminate) |
| `python control/podctl.py status` | وضعیت، نشانی، مدت روشن بودن، هزینهٔ تقریبی |
| `python control/podctl.py panel` | صفحهٔ تست همراه دکمه‌های روشن و خاموش |
| `python control/podctl.py train` | شروع آموزش؛ `train-status` وضعیت، `train-cancel` لغو |

- اگر GPU پاد قبلی گرفته شده باشد، پاد تازه‌ای با همان image و همان volume ساخته می‌شود. پاد قدیمی خودکار حذف نمی‌شود؛ گاهی در RunPod پادهای متوقف‌شدهٔ اضافه را حذف کنید. داده‌ها روی volume‌اند و با حذف پاد از بین نمی‌روند.
- فقط کارت‌هایی با دست‌کم ۳۲ گیگابایت حافظه انتخاب می‌شوند (`MIN_GPU_GB` در `control/.env`)؛ ارزان‌ترها اول امتحان می‌شوند: RTX A6000، A40، L40 و بعد بقیه.
- پس از ساخت image تازه، `IMAGE` را در `control/.env` عوض کنید؛ پادهای image قبلی دیگر روشن نمی‌شوند.
- آموزش دست‌کم ۲۰ جملهٔ آموزشی و ۵ جملهٔ تست می‌خواهد (حدود ۳۵ اصلاح). هنگام آموزش متن زنده و دقیق هر دو قطع‌اند. مدل تازه فقط وقتی فعال می‌شود که روی همان جمله‌های تست بهتر از مدل فعلی باشد.

## API

همه به‌جز `/` و `/health` سرآیند `Authorization: Bearer KEY` می‌خواهند.

| مسیر | کار |
|---|---|
| `GET /health` | آماده بودن، وضعیت دو مدل، ثانیه‌های مانده تا خاموشی |
| `WS /v1/stream` | صدای PCM16 تک‌کاناله ۱۶ کیلوهرتز؛ قالب پیام‌ها بالای `app/stream.py` |
| `GET/POST/DELETE /v1/glossary` | واژه‌نامه؛ از جملهٔ بعد اثر دارد |
| `POST/DELETE /v1/replacements` | جدول جایگزینی |
| `GET /v1/corrections`، `PUT/DELETE /v1/corrections/{id}`، `GET …/audio` | اصلاح‌ها و صدای آن‌ها |
| `POST/GET /v1/training`، `POST /v1/training/cancel` | آموزش |
| `GET /v1/models`، `POST /v1/models/{version}/activate` | نسخه‌ها، نتیجهٔ ارزیابی و برگشت به نسخهٔ قبلی |
| `GET/PUT /v1/settings` | `idle_minutes` (پیش‌فرض ۳۰)، `pause_ms`، `language`، `initial_prompt` |
| `GET/POST/DELETE /v1/keys` | کلید برای افراد یا دستگاه‌های دیگر (فقط مدیر) |

صدای هر جمله تا ذخیره شدن اصلاحش فقط در حافظه است (حداکثر ۱۲ ساعت).

## روی volume

`/workspace/models/` مدل‌ها و نسخه‌های آموزش‌دیده با `eval.json`؛ `/workspace/data/` صداها و `metadata.jsonl`؛ `/workspace/config/` واژه‌نامه، جایگزینی‌ها، اثر کلیدها و مدل فعال؛ `/workspace/hf/` حافظهٔ Hugging Face. حدود ۱۵٪ اصلاح‌ها برای همیشه جملهٔ تست‌اند و وارد آموزش نمی‌شوند.

## تست کد

`python -m pytest tests` بدون مدل و بدون RunPod اجرا می‌شود. `tests/end_to_end.py` کل سرور را با Whisper tiny روی CPU و مدل زندهٔ ساختگی اجرا می‌کند؛ این فقط کنترل کد است و دربارهٔ سرعت یا کیفیت روی RunPod چیزی نمی‌گوید.

## هنوز روی RunPod دیده نشده

متن زنده زیر یک ثانیه، آماده شدن زیر سه دقیقه، WebSocket از راه proxy و خاموش شدن پاد با کلید خودش.
