import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report
import threading
import os
# ═══════════════════════════════ THEME ═══════════════════════════════
BG_COLOR     = "#f4f6f9"
PRIMARY_COLOR = "#2c3e50"
ACCENT_COLOR = "#3498db"
BTN_COLOR    = "#27ae60"
BTN_FG       = "white"
TEXT_COLOR   = "#333333"
FONT_LABEL   = ("Arial", 12, "bold")
FONT_ENTRY   = ("Arial", 12)

# ═══════════════════════ RULE-BASED CLASSIFIER ═══════════════════════
# مستخرجة من تحليل قاعدة البيانات — تطبق قبل النموذج
def rule_based_classify(row: dict) -> int | None:
    """
    يرجع الفئة (0/1/2) إذا تطابقت القواعد الصريحة، وإلا None للنموذج.
    مستندة على:
      - المخالفة (0): has_moral_element=0, damage_level=0, violence=0, weapon=0
      - الجناية  (2): weapon=1 OR damage_level>=3
                      OR (damage_level>=2 AND aggravating_factors=1 AND violence=1)
    """
    dm   = int(row['damage_level'])
    wpn  = int(row['weapon_used'])
    vio  = int(row['violence_used'])
    mor  = int(row['has_moral_element'])
    agg  = int(row['aggravating_factors'])
    mat  = int(row['has_material_element'])
    rec  = int(row['recidivism'])
    mit  = int(row['mitigating_factors'])

    # ── قواعد المخالفة (0) ────────────────────────────────────────────
    # لا ركن معنوي + لا ضرر + لا عنف + لا سلاح → مخالفة مؤكدة
    if mor == 0 and dm == 0 and vio == 0 and wpn == 0:
        return 0

    # ── قواعد الجناية (2) ────────────────────────────────────────────
    # وجود سلاح → جناية
    if wpn == 1:
        return 2
    # ضرر شديد جداً (4 = وفاة) → جناية
    if dm >= 4:
        return 2
    # ضرر كبير (3) → جناية
    if dm == 3:
        return 2
    # ضرر متوسط (2) + عنف + تشديد → جناية
    if dm == 2 and vio == 1 and agg == 1:
        return 2
    # ضرر متوسط (2) + لا تخفيف + عود → جناية
    if dm == 2 and mit == 0 and rec == 1 and agg == 1:
        return 2

    # ── الباقي للنموذج ────────────────────────────────────────────────
    return None


# ═══════════════════════ DATASET LOADING ═══════════════════════════
try:
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.csv")
    df = pd.read_csv(db_path)

    FEATURE_FIELDS = [
        'has_material_element', 'has_moral_element', 'damage_level',
        'violence_used', 'weapon_used', 'aggravating_factors',
        'mitigating_factors', 'recidivism'
    ]

    crime_names = sorted(df['crime_name'].dropna().unique().tolist())

    # القيم الأكثر تكراراً (mode) لكل جريمة — أفضل من الوسيط
    crime_defaults = {}
    for crime in crime_names:
        subset = df[df['crime_name'] == crime]
        crime_defaults[crime] = {
            field: str(int(subset[field].mode()[0])) for field in FEATURE_FIELDS
        }

    options = {
        field: sorted(df[field].dropna().astype(int).astype(str).unique().tolist())
        for field in FEATURE_FIELDS
    }

except Exception as e:
    df = None
    crime_names = []
    crime_defaults = {}
    options = {}
    FEATURE_FIELDS = []


# ═══════════════════════════ HELPERS ═══════════════════════════════
def create_button(parent, text, command, bg=BTN_COLOR, fg=BTN_FG, **kw):
    return tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                     font=("Arial", 13, "bold"), relief="flat",
                     padx=20, pady=8, cursor="hand2", **kw)


CATEGORY_LABEL = {
    0: "🟡  مخالفة  (Contravention)",
    1: "🟠  جنحة    (Misdemeanor)",
    2: "🔴  جناية   (Felony)",
}


# ═══════════════════════════ APP ═══════════════════════════════════
class LegalApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("نظام تصنيف الجرائم القانونية")
        self.geometry("1000x920")
        self.configure(bg=BG_COLOR)

        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TNotebook", background=BG_COLOR)
        style.configure("TNotebook.Tab", font=("Arial", 12, "bold"), padding=[15, 5])
        style.configure("Treeview.Heading", font=("Arial", 11, "bold"),
                        background=PRIMARY_COLOR, foreground="white")
        style.configure("Treeview", font=("Arial", 11), rowheight=30)

        MainPage(parent=self, controller=self).pack(fill="both", expand=True)


# ══════════════════════════ MAIN PAGE ══════════════════════════════
class MainPage(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG_COLOR)

        self.best_model_name = ""
        self.trained_pipelines = {}
        self.X = self.y = None

        # ─ Header ─────────────────────────────────────────────────
        header = tk.Frame(self, bg=PRIMARY_COLOR, pady=15)
        header.pack(fill="x")
        tk.Label(header, text="نظام الذكاء الاصطناعي لتصنيف الجرائم",
                 font=("Arial", 18, "bold"), bg=PRIMARY_COLOR, fg="white").pack(side="right", padx=20)

        # ─ Notebook ───────────────────────────────────────────────
        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True, padx=20, pady=20)

        self.eval_frame = tk.Frame(nb, bg="white")
        nb.add(self.eval_frame, text="تقييم الخوارزميات  (Evaluation)")

        self.pred_frame = tk.Frame(nb, bg="white")
        nb.add(self.pred_frame, text="تصنيف الجريمة  (Classification)")

        self.setup_eval_tab()
        self.setup_pred_tab()

    # ══════════════════ EVALUATION TAB ══════════════════
    def setup_eval_tab(self):
        tk.Frame(self.eval_frame, bg="white").pack(fill="x", pady=20)
        create_button(self.eval_frame, text="▶  بدء تقييم وتدريب الخوارزميات",
                      command=self.run_evaluations_thread, bg=ACCENT_COLOR).pack(pady=10)

        cols = ("Model", "CV Accuracy", "Note")
        self.tree = ttk.Treeview(self.eval_frame, columns=cols, show='headings')
        self.tree.heading("Model",       text="الخوارزمية")
        self.tree.heading("CV Accuracy", text="دقة CV (Stratified 5-Fold)")
        self.tree.heading("Note",        text="ملاحظة")
        self.tree.column("Model",       width=200, anchor="center")
        self.tree.column("CV Accuracy", width=220, anchor="center")
        self.tree.column("Note",        width=200, anchor="center")
        self.tree.pack(fill='both', expand=True, padx=30, pady=10)

        self.best_lbl = tk.Label(self.eval_frame,
                                 text="أفضل خوارزمية: لم يتم التقييم بعد",
                                 font=("Arial", 15, "bold"), bg="white", fg=TEXT_COLOR)
        self.best_lbl.pack(pady=15)

    # ══════════════════ CLASSIFICATION TAB ══════════════════
    def setup_pred_tab(self):
        # ── اختيار اسم الجريمة ──────────────────────────────────
        sel_frame = tk.Frame(self.pred_frame, bg="#eaf4fb", relief="groove",
                             bd=1, padx=20, pady=12)
        sel_frame.pack(fill="x", padx=30, pady=(20, 5))

        tk.Label(sel_frame, text="اختر اسم الجريمة:",
                 font=("Arial", 13, "bold"), bg="#eaf4fb",
                 fg=PRIMARY_COLOR).pack(side="right", padx=(0, 10))

        self.crime_combo = ttk.Combobox(sel_frame, values=crime_names,
                                        font=("Arial", 12), state="readonly", width=42)
        self.crime_combo.pack(side="right")
        if crime_names:
            self.crime_combo.current(0)

        tk.Button(sel_frame, text="تعبئة تلقائية ▶",
                  command=self.autofill_from_crime,
                  bg=PRIMARY_COLOR, fg="white",
                  font=("Arial", 11, "bold"), relief="flat",
                  padx=10, pady=5, cursor="hand2").pack(side="left")

        # ── حقول الإدخال ────────────────────────────────────────
        field_labels = {
            'has_material_element': 'الركن المادي:',
            'has_moral_element':    'الركن المعنوي:',
            'damage_level':         'مستوى الضرر (0-4):',
            'violence_used':        'استخدام العنف:',
            'weapon_used':          'استخدام السلاح:',
            'aggravating_factors':  'ظروف التشديد:',
            'mitigating_factors':   'الأعذار المخففة:',
            'recidivism':           'العود:',
        }
        self.inputs = {}
        container = tk.Frame(self.pred_frame, bg="white")
        container.pack(pady=10)

        for i, field in enumerate(FEATURE_FIELDS):
            row, col = divmod(i, 2)
            col *= 2
            tk.Label(container, text=field_labels[field], font=FONT_LABEL,
                     bg="white", fg=TEXT_COLOR).grid(
                row=row, column=col+1, padx=(10, 25), pady=8, sticky='e')
            cb = ttk.Combobox(container, values=options.get(field, []),
                              font=FONT_ENTRY, justify="center",
                              state="readonly", width=20)
            cb.grid(row=row, column=col, padx=10, pady=8, sticky='w')
            if options.get(field):
                cb.current(0)
            self.inputs[field] = cb

        # ── زر التصنيف ──────────────────────────────────────────
        create_button(self.pred_frame, text="◀  تصنيف الجريمة الآن",
                      command=self.predict, bg=ACCENT_COLOR).pack(pady=10)

        # ── النتائج ─────────────────────────────────────────────
        res_frame = tk.Frame(self.pred_frame, bg="white")
        res_frame.pack(fill="both", expand=True, pady=5)

        # مؤشر: هل النتيجة من القواعد أم النموذج
        self.method_lbl = tk.Label(res_frame, text="", font=("Arial", 10, "italic"),
                                   bg="white", fg="#888888")
        self.method_lbl.pack()

        self.result_best_lbl = tk.Label(res_frame, text="",
                                        font=("Arial", 20, "bold"),
                                        bg="white", fg=BTN_COLOR)
        self.result_best_lbl.pack(pady=5)

        self.result_others_lbl = tk.Label(res_frame, text="",
                                          font=("Arial", 11, "bold"),
                                          bg="white", fg="#e74c3c", justify="center")
        self.result_others_lbl.pack(pady=5)

    # ══════════════════ AUTO-FILL ══════════════════
    def autofill_from_crime(self):
        sel = self.crime_combo.get()
        if not sel or sel not in crime_defaults:
            messagebox.showwarning("تنبيه", "اختر جريمة أولاً.")
            return
        for field, cb in self.inputs.items():
            val = crime_defaults[sel].get(field, "")
            if val in options.get(field, []):
                cb.set(val)

    # ══════════════════ TRAINING ══════════════════
    def run_evaluations_thread(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.best_lbl.config(
            text="جاري التقييم والتدريب... يرجى الانتظار", fg=ACCENT_COLOR)
        threading.Thread(target=self.run_evaluations, daemon=True).start()

    def run_evaluations(self):
        try:
            db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.csv")
            dataset = pd.read_csv(db_path)
            self.X = dataset[FEATURE_FIELDS].copy()
            self.y = dataset['crime_category'].astype(int)

            preprocessor = ColumnTransformer(
                transformers=[('num', StandardScaler(), FEATURE_FIELDS)]
            )

            # ── نماذج محسّنة بناءً على طبيعة البيانات ──────────
            models = [
                # Decision Tree محدود العمق لتجنب الإفراط في التطبيق
                ('Decision Tree',
                 DecisionTreeClassifier(
                     random_state=42,
                     max_depth=6,
                     min_samples_leaf=4,
                     class_weight='balanced')),

                # Random Forest مع class_weight لمعالجة عدم التوازن
                ('Random Forest',
                 RandomForestClassifier(
                     n_estimators=300,
                     random_state=42,
                     max_depth=8,
                     min_samples_leaf=3,
                     class_weight='balanced',
                     max_features='sqrt')),

                # Gradient Boosting — قوي على البيانات الجدولية
                ('Gradient Boosting',
                 GradientBoostingClassifier(
                     n_estimators=200,
                     learning_rate=0.08,
                     max_depth=4,
                     min_samples_leaf=4,
                     random_state=42)),

                # Logistic Regression مع تنظيم
                ('Logistic Regression',
                 LogisticRegression(
                     max_iter=2000,
                     C=0.5,
                     class_weight='balanced',
                     solver='lbfgs')),

                # SVC مع class_weight
                ('SVC',
                 SVC(
                     kernel='rbf',
                     C=5,
                     gamma='scale',
                     class_weight='balanced')),
            ]

            best_acc = -1
            self.best_model_name = ""
            self.trained_pipelines = {}

            # StratifiedKFold يحافظ على نسب الفئات في كل fold
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            for name, model in models:
                pipeline = Pipeline([
                    ('preprocessor', preprocessor),
                    ('classifier',   model)
                ])

                cv_scores = cross_val_score(
                    pipeline, self.X, self.y,
                    cv=skf, scoring='accuracy')
                acc = cv_scores.mean() * 100

                note = "✅ ممتاز" if acc >= 90 else ("⚠️ جيد" if acc >= 75 else "❌ ضعيف")
                self.after(0, lambda n=name, a=acc, s=cv_scores.std(), nt=note:
                           self.tree.insert('', tk.END, values=(n, f"{a:.2f}%  ±{s*100:.1f}%", nt)))

                pipeline.fit(self.X, self.y)
                self.trained_pipelines[name] = pipeline

                if acc > best_acc:
                    best_acc = acc
                    self.best_model_name = name

            self.after(0, lambda b=self.best_model_name, a=best_acc:
                       self.best_lbl.config(
                           text=f"✅  الخوارزمية الأفضل: {b}"
                                f"   |   دقة CV: {a:.2f}%",
                           fg=BTN_COLOR))

        except Exception as e:
            err_msg = str(e)
            self.after(0, lambda err=err_msg: self.best_lbl.config(text=f"خطأ: {err}", fg="red"))

    # ══════════════════ PREDICTION ══════════════════
    def predict(self):
        if not self.trained_pipelines:
            messagebox.showerror("خطأ", "قم بتدريب الخوارزميات أولاً.")
            return

        try:
            row = {}
            for field, cb in self.inputs.items():
                val = cb.get().strip()
                if not val:
                    raise ValueError(f"الحقل '{field}' فارغ.")
                row[field] = float(val)

            # ── 1) تحقق من القواعد الصريحة أولاً ─────────────────
            rule_result = rule_based_classify(row)

            df_input = pd.DataFrame([row])

            if rule_result is not None:
                # القواعد حسمت النتيجة
                self.method_lbl.config(
                    text="🔒  النتيجة محددة بقواعد قانونية صريحة (Rule-Based)")
                self.result_best_lbl.config(
                    text=f"الجريمة: {self.crime_combo.get()}\n"
                         f"التصنيف النهائي:\n{CATEGORY_LABEL[rule_result]}")
                self.result_others_lbl.config(text="")

            else:
                # ── 2) القواعد غير حاسمة → النموذج يُقرّر ─────────
                self.method_lbl.config(
                    text="🤖  النتيجة من نموذج الذكاء الاصطناعي (ML Model)")

                best_code = self.trained_pipelines[self.best_model_name].predict(df_input)[0]
                self.result_best_lbl.config(
                    text=f"الجريمة: {self.crime_combo.get()}\n"
                         f"التصنيف ({self.best_model_name}):\n"
                         f"{CATEGORY_LABEL[int(best_code)]}")

                others = "توقعات بقية الخوارزميات:\n"
                for name, pipe in self.trained_pipelines.items():
                    if name != self.best_model_name:
                        code = pipe.predict(df_input)[0]
                        others += f"{name}: {CATEGORY_LABEL[int(code)]}\n"
                self.result_others_lbl.config(text=others)

        except Exception as e:
            messagebox.showerror("خطأ في التصنيف", str(e))


if __name__ == "__main__":
    LegalApp().mainloop()
