# T5.9 — Stability Fix

## الهدف
معالجة اختفاء الخطوط بعد التعرف من نسخة vision pro.zip، مع دمج تعديلات T4 من AR_Word_Search22.rar. لا تستبدلي المشروع كاملاً ولا تشغلي سكربتات patches القديمة بعد هذه النسخة.

## التغييرات
- دمج التحقق من توزيع نقاط LK عند القفل والتجديد، وتصحيح الانحراف كل 60 إطاراً. بقيت تحسينات T5 السابقة وواجهة occlusion_provider وDetection منخفض الدقة مع fallback.
- علامة periodic_anchor_check تميّز فحص الانحراف الدوري عن إعادة اكتشاف بعد فقدان التتبع. القرار ما زال بحاجة إلى Pose صالح وNCC صالح وهوية الشبكة.
- WAITING_FOR_STABILITY ليس دليلاً على تغيير الورقة. نحتفظ بالحل السابق عند وجود قراءة مطابقة أو NCC Agreement >= 92% ودون تناقض معتبر. يسمح بخطأ مؤقت لا يتجاوز 2% من الحروف المعروفة عند هوية قوية، ولا يقبل حلاً مؤكداً مخالفاً. لا يتم تغيير مصفوفة الحروف المخزنة بهذا الاستثناء، ولا رسم كلمات جديدة منها.
- لا نخفّض MIN_BLUR أو MIN_TRACKED_POINTS أو شروط RANSAC أو Temporal Voting. عند فقدان Tracking أو تغيير الورقة يختفي الرسم، ولا يُستخدم Pose قديم.
- Debug يوضح أسباب Recognition وSearch؛ CSV يضيف blur_score وmotion_score وحالة القراءة وdrift_check ووسيط زمن العامل لآخر 30 نتيجة مقبولة. 
- لا تغيير في خوارزميات Occlusion، Projection، One Euro Filter أو طريقة بناء Overlay.

## التثبيت
فكّي الضغط في مجلد المشروع الذي يحتوي src وar_wordsearch، ثم من PowerShell في نفس المجلد:
```powershell
.\.venv_t5\Scripts\Activate.ps1
python .\T5_09_Stability_Fix\install_t5_09.py
```
السكربت يتحقق من نسخة ملفاتك قبل الكتابة ويحتفظ بنسخة احتياطية داخل backups. لو ظهر STOP أرسلي الرسالة ولا تستبدلي الملفات يدوياً.

## اختبارات
```powershell
python -m unittest discover -s tests/T5 -p "test_*.py" -v
python -m unittest discover -s tests/T4 -v
```
افتحي notebooks/T5/T5_09_Stability_Fix.ipynb واختاري .venv_t5. النوتبوك يحتوي اختباراً بصرياً على صورة حقيقية من المشروع مع Known Translation ومحاكاة واجهة T4، وليس اختبار كاميرا.
تم تنفيذ 84 اختبار T5 هنا: 75 نجح، 9 تخطيت لعدم توفر OpenCV. خلايا النوتبوك البصرية نجحت مع NumPy. اختبارات T4/OpenCV والكاميرا تحتاج جهازك.

## اختبار الكاميرا
```powershell
python -m ar_wordsearch --source 1 --words data/T3/fixtures/computer_vision/words.txt --debug --normalize-lighting
```
اختبري الثبات ثم الحركة والميل ثم حجب جزء الشبكة بعد التعرف وتبديل الورقة. Q للخروج وS لحفظ الصورة الأصلية عند المشكلة. أرسلي أحدث CSV في outputs/t5. لا نفترض نجاح اختبار الكاميرا قبل قياسه.
لا تزال مشكلة الكلمات الناقصة وبدء التعرف مع الحجب بحاجة إلى تحليل بعد هذه المرحلة، وكذلك فشل Tracking الحقيقي عند الحركة أو الحجب الكبير. هذه النسخة لا تدّعي حلها.
