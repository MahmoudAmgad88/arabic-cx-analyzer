from itertools import product
from pathlib import Path

import pandas as pd


SEED = 42

TEMPLATES = {
    "complaint": [
        "أنا متضايق جدا من {item}",
        "عايز أقدم شكوى بسبب {item}",
        "بصراحة مش عاجبني {item}",
        "مش معقول يحصل كده في {item}",
        "أنا زهقت من {item}",
        "محتاج حد مسؤول يراجع موضوع {item}",
    ],

    "billing": [
        "ممكن أعرف تفاصيل {item}",
        "في مشكلة عندي في {item}",
        "عايز أراجع {item}",
        "مش فاهم اللي حصل في {item}",
        "محتاج توضيح بخصوص {item}",
        "ممكن حد يراجعلي {item}",
    ],

    "technical_issue": [
        "عندي مشكلة في {item}",
        "مش قادر أستخدم {item}",
        "محتاج مساعدة عشان {item} مش شغال",
        "هو ليه {item} بيفصل كل شوية",
        "ممكن تشوفوا سبب عطل {item}",
        "بقالي فترة بعاني من مشاكل في {item}",
    ],

    "cancellation": [
        "عايز ألغي {item}",
        "ممكن توقفولي {item}",
        "مش عايز أكمل في {item}",
        "محتاج أعرف إجراءات إلغاء {item}",
        "عايز أنهي اشتراكي في {item}",
        "لو سمحتوا مش عايز تجديد {item}",
    ],

    "inquiry": [
        "ممكن أعرف {item}",
        "عايز أستفسر عن {item}",
        "محتاج معلومات عن {item}",
        "ممكن حد يشرحلي {item}",
        "كنت بسأل على {item}",
        "فين ألاقي تفاصيل عن {item}",
    ],
}


TOPICS = {
    "complaint": [
        "معاملة الموظفين",
        "تأخير الرد",
        "أسلوب خدمة العملاء",
        "الانتظار في الفرع",
        "تجاهل طلباتي",
    ],

    "billing": [
        "فاتورة الشهر ده",
        "الرصيد المتبقي",
        "المبلغ اللي اتخصم",
        "تكلفة الباقة",
        "عملية الدفع الأخيرة",
    ],

    "technical_issue": [
        "النت الأرضي",
        "الراوتر",
        "تطبيق الشركة",
        "الإنترنت على الموبايل",
        "الخط الأرضي",
    ],

    "cancellation": [
        "الباقة الشهرية",
        "خدمة الكول تون",
        "اشتراك الإنترنت",
        "الخدمة الإضافية",
        "الباقة الحالية",
    ],

    "inquiry": [
        "مواعيد الفروع",
        "الباقات المتاحة",
        "العروض الجديدة",
        "طريقة الاشتراك",
        "شروط التعاقد",
    ],
}


PREFIXES = [
    "",
    "لو سمحت ",
    "مساء الخير، ",
    "بعد إذنك ",
]

def generate_intent_data() -> pd.DataFrame:
    """Generate synthetic Egyptian Arabic intent messages."""

    records = []

    for intent, templates in TEMPLATES.items():

        for template_idx, template in enumerate(templates):

            template_id = f"{intent}_{template_idx}"

            for item, prefix in product(
                TOPICS[intent], PREFIXES
            ):

                message = prefix + template.format(item=item)

                records.append({
                    "text": message,
                    "intent": intent,
                    "template_id": template_id,
                    "topic": item,
                    "is_synthetic": True,
                    "language": "egyptian_arabic",
                })

    df = pd.DataFrame(records)

    df = df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    df.insert(0, "message_id", range(1, len(df) + 1))

    return df

if __name__ == "__main__":

    df = generate_intent_data()

    assert len(df) == 600
    assert df["text"].is_unique
    assert df["intent"].nunique() == 5
    assert df["template_id"].nunique() == 30
    assert df["is_synthetic"].all()
    assert df["intent"].value_counts().eq(120).all()

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "synthetic_intent.csv"

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("Synthetic dataset generated successfully")

    print("\nDataset shape:", df.shape)

    print("\nIntent distribution:")
    print(df["intent"].value_counts())

    print("\nUnique templates:", df["template_id"].nunique())

    print("\nDuplicate messages:", df["text"].duplicated().sum())

    print("\nSaved to:", output_path)