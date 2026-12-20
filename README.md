# Crypto Insight Forecast — واجهات المشروع

## التشغيل
```bash
pip install -r requirements.txt
streamlit run app.py
```

## الصفحات
Dashboard، بيانات السوق، التحليل الفني، تحليل السوق، التجميع الذكي، التنبؤ، تقييم النماذج، التقارير والتنزيل.

## مبدأ التصميم
جميع الصفحات جاهزة لاستقبال البيانات من طبقة `services/application_service.py`. عند غياب الدوال تظهر حالات توضيحية بدلاً من بيانات مصطنعة أو أخطاء غير معالجة.

راجع `docs/PAGE_INTEGRATION_GUIDE.md` قبل دمج وظائف أعضاء الفريق.
