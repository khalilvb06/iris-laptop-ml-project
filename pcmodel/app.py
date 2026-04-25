import tkinter as tk
from tkinter import ttk, messagebox
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
import threading

DB_FILE = 'users.db'

# Theme colors
BG_COLOR = "#f4f6f9"
PRIMARY_COLOR = "#2c3e50"
ACCENT_COLOR = "#3498db"
BTN_COLOR = "#27ae60" # Green
BTN_FG = "white"
TEXT_COLOR = "#333333"
FONT_TITLE = ("Arial", 24, "bold")
FONT_LABEL = ("Arial", 12, "bold")
FONT_ENTRY = ("Arial", 12)

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE, password TEXT)''')
    conn.commit()
    conn.close()

# Load options for Comboboxes from Dataset
try:
    df = pd.read_csv("LaptopPriceDZ.csv")
    options = {
        'brand': sorted(df['brand'].dropna().unique().tolist()),
        'model': sorted(df['model'].dropna().unique().tolist()),
        'processor': sorted(df['processor'].dropna().astype(str).unique().tolist()),
        'cpu_gen': sorted(df['cpu_gen'].dropna().astype(str).unique().tolist(), key=lambda x: float(x)),
        'ram_gb': sorted(df['ram_gb'].dropna().astype(str).unique().tolist(), key=lambda x: float(x)),
        'storage_gb': sorted(df['storage_gb'].dropna().astype(str).unique().tolist(), key=lambda x: float(x)),
        'storage_type': sorted(df['storage_type'].dropna().astype(str).unique().tolist()),
        'screen_size': sorted(df['screen_size'].dropna().astype(str).unique().tolist(), key=lambda x: float(x)),
        'gpu': sorted(df['gpu'].dropna().astype(str).unique().tolist()),
        'battery_hours': sorted(df['battery_hours'].dropna().astype(str).unique().tolist(), key=lambda x: float(x)),
        'condition': sorted(df['condition'].dropna().astype(str).unique().tolist())
    }
    
    # Create mapping of brand to models for dynamic combobox
    brand_models_map = {}
    for brand in options['brand']:
        brand_models_map[brand] = sorted(df[df['brand'] == brand]['model'].dropna().astype(str).unique().tolist())
except:
    options = {}
    brand_models_map = {}

class LaptopApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("نظام توقع أسعار الحواسيب المحمولة")
        self.geometry("950x850")
        self.configure(bg=BG_COLOR)
        
        # Configure styles
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TNotebook", background=BG_COLOR)
        style.configure("TNotebook.Tab", font=("Arial", 12, "bold"), padding=[15, 5])
        style.configure("Treeview.Heading", font=("Arial", 11, "bold"), background=PRIMARY_COLOR, foreground="white")
        style.configure("Treeview", font=("Arial", 11), rowheight=30)
        
        init_db()
        
        self.container = tk.Frame(self, bg=BG_COLOR)
        self.container.pack(fill="both", expand=True)
        
        self.frames = {}
        for F in (LoginPage, SignupPage, MainPage):
            page_name = F.__name__
            frame = F(parent=self.container, controller=self)
            self.frames[page_name] = frame
            frame.grid(row=0, column=0, sticky="nsew")
            
        self.show_frame("LoginPage")
        
    def show_frame(self, page_name):
        frame = self.frames[page_name]
        frame.tkraise()

def create_button(parent, text, command, bg=BTN_COLOR, fg=BTN_FG):
    return tk.Button(parent, text=text, command=command, bg=bg, fg=fg, 
                     font=("Arial", 13, "bold"), relief="flat", padx=20, pady=8, cursor="hand2")

class LoginPage(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG_COLOR)
        self.controller = controller
        
        inner = tk.Frame(self, bg="white", padx=50, pady=50, relief="flat")
        inner.place(relx=0.5, rely=0.5, anchor="center")
        
        tk.Label(inner, text="تسجيل الدخول", font=FONT_TITLE, bg="white", fg=PRIMARY_COLOR).pack(pady=(0, 30))
        
        tk.Label(inner, text="اسم المستخدم:", font=FONT_LABEL, bg="white", fg=TEXT_COLOR).pack(anchor="e")
        self.username_entry = tk.Entry(inner, font=FONT_ENTRY, justify="right", width=30, bg="#f8f9fa", relief="solid")
        self.username_entry.pack(pady=(5, 20), ipady=8)
        
        tk.Label(inner, text="كلمة المرور:", font=FONT_LABEL, bg="white", fg=TEXT_COLOR).pack(anchor="e")
        self.password_entry = tk.Entry(inner, show="*", font=FONT_ENTRY, justify="right", width=30, bg="#f8f9fa", relief="solid")
        self.password_entry.pack(pady=(5, 30), ipady=8)
        
        create_button(inner, text="دخول", command=self.login).pack(fill="x", pady=5)
        
        link = tk.Label(inner, text="ليس لديك حساب؟ إنشاء حساب جديد", font=("Arial", 11, "underline"), bg="white", fg=ACCENT_COLOR, cursor="hand2")
        link.pack(pady=15)
        link.bind("<Button-1>", lambda e: controller.show_frame("SignupPage"))
        
    def login(self):
        username = self.username_entry.get()
        password = self.password_entry.get()
        
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
        user = c.fetchone()
        conn.close()
        
        if user:
            self.controller.show_frame("MainPage")
            self.username_entry.delete(0, tk.END)
            self.password_entry.delete(0, tk.END)
        else:
            messagebox.showerror("خطأ", "اسم المستخدم أو كلمة المرور غير صحيحة")

class SignupPage(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG_COLOR)
        self.controller = controller
        
        inner = tk.Frame(self, bg="white", padx=50, pady=50, relief="flat")
        inner.place(relx=0.5, rely=0.5, anchor="center")
        
        tk.Label(inner, text="إنشاء حساب جديد", font=FONT_TITLE, bg="white", fg=PRIMARY_COLOR).pack(pady=(0, 30))
        
        tk.Label(inner, text="اسم المستخدم:", font=FONT_LABEL, bg="white", fg=TEXT_COLOR).pack(anchor="e")
        self.username_entry = tk.Entry(inner, font=FONT_ENTRY, justify="right", width=30, bg="#f8f9fa", relief="solid")
        self.username_entry.pack(pady=(5, 20), ipady=8)
        
        tk.Label(inner, text="كلمة المرور:", font=FONT_LABEL, bg="white", fg=TEXT_COLOR).pack(anchor="e")
        self.password_entry = tk.Entry(inner, show="*", font=FONT_ENTRY, justify="right", width=30, bg="#f8f9fa", relief="solid")
        self.password_entry.pack(pady=(5, 30), ipady=8)
        
        create_button(inner, text="تسجيل", command=self.signup).pack(fill="x", pady=5)
        
        link = tk.Label(inner, text="العودة إلى صفحة تسجيل الدخول", font=("Arial", 11, "underline"), bg="white", fg=ACCENT_COLOR, cursor="hand2")
        link.pack(pady=15)
        link.bind("<Button-1>", lambda e: controller.show_frame("LoginPage"))
        
    def signup(self):
        username = self.username_entry.get()
        password = self.password_entry.get()
        
        if not username or not password:
            messagebox.showerror("خطأ", "يرجى ملء جميع الحقول")
            return
            
        try:
            conn = sqlite3.connect(DB_FILE)
            c = conn.cursor()
            c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            conn.close()
            messagebox.showinfo("نجاح", "تم إنشاء الحساب بنجاح!")
            self.username_entry.delete(0, tk.END)
            self.password_entry.delete(0, tk.END)
            self.controller.show_frame("LoginPage")
        except sqlite3.IntegrityError:
            messagebox.showerror("خطأ", "اسم المستخدم موجود مسبقاً")

class MainPage(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG_COLOR)
        self.controller = controller
        
        self.best_model_name = ""
        self.trained_pipelines = {}
        self.X = None
        self.y = None
        
        header = tk.Frame(self, bg=PRIMARY_COLOR, pady=15)
        header.pack(fill="x")
        
        tk.Label(header, text="نظام الذكاء الاصطناعي لتوقع أسعار الحواسيب", font=("Arial", 18, "bold"), bg=PRIMARY_COLOR, fg="white").pack(side="right", padx=20)
        tk.Button(header, text="تسجيل الخروج", command=lambda: controller.show_frame("LoginPage"), bg="#e74c3c", fg="white", font=("Arial", 11, "bold"), relief="flat", cursor="hand2", padx=15, pady=5).pack(side="left", padx=20)
        
        # Notebook setup
        notebook = ttk.Notebook(self)
        notebook.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Evaluation Tab
        self.eval_frame = tk.Frame(notebook, bg="white")
        notebook.add(self.eval_frame, text="تقييم الخوارزميات (Evaluation)")
        
        # Prediction Tab
        self.pred_frame = tk.Frame(notebook, bg="white")
        notebook.add(self.pred_frame, text="توقع السعر (Prediction)")
        
        self.setup_eval_tab()
        self.setup_pred_tab()

    def setup_eval_tab(self):
        top_frame = tk.Frame(self.eval_frame, bg="white")
        top_frame.pack(fill="x", pady=20)
        
        create_button(top_frame, text="بدء تقييم وتدريب الخوارزميات", command=self.run_evaluations_thread, bg=ACCENT_COLOR).pack()
        
        columns = ("Model", "RMSE")
        self.tree = ttk.Treeview(self.eval_frame, columns=columns, show='headings')
        self.tree.heading("Model", text="اسم الخوارزمية (Model)")
        self.tree.heading("RMSE", text="نسبة الخطأ RMSE (الأقل هو الأفضل)")
        self.tree.pack(fill='both', expand=True, padx=50, pady=10)
        
        self.best_lbl = tk.Label(self.eval_frame, text="أفضل خوارزمية: لم يتم التقييم بعد", font=("Arial", 16, "bold"), bg="white", fg=TEXT_COLOR)
        self.best_lbl.pack(pady=20)
        
    def setup_pred_tab(self):
        # Arabic labels dictionary
        field_labels = {
            'brand': 'الماركة (Brand):',
            'model': 'الموديل (Model):',
            'processor': 'المعالج (Processor):',
            'cpu_gen': 'الجيل (CPU Gen):',
            'ram_gb': 'حجم الرام (RAM GB):',
            'storage_gb': 'سعة التخزين (Storage GB):',
            'storage_type': 'نوع التخزين (Storage Type):',
            'screen_size': 'حجم الشاشة (Screen Size):',
            'gpu': 'كرت الشاشة (GPU):',
            'battery_hours': 'عمر البطارية بالساعات:',
            'condition': 'حالة الجهاز (Condition):'
        }
        
        fields = list(field_labels.keys())
        self.inputs = {}
        
        input_container = tk.Frame(self.pred_frame, bg="white")
        input_container.pack(pady=20)
        
        # Grid layout Right-to-Left
        for i, field in enumerate(fields):
            row = i // 2
            col = (i % 2) * 2
            
            # Label
            tk.Label(input_container, text=field_labels[field], font=FONT_LABEL, bg="white", fg=TEXT_COLOR).grid(row=row, column=col+1, padx=(10, 30), pady=10, sticky='e')
            
            # Combobox instead of Entry
            combo = ttk.Combobox(input_container, values=options.get(field, []), font=FONT_ENTRY, justify="center", state="readonly", width=22)
            combo.grid(row=row, column=col, padx=10, pady=10, sticky='w')
            if options.get(field):
                combo.current(0)
            self.inputs[field] = combo
            
        # Bind the brand combobox to update the models list
        self.inputs['brand'].bind("<<ComboboxSelected>>", self.update_models)
            
        btn_frame = tk.Frame(self.pred_frame, bg="white")
        btn_frame.pack(fill="x", pady=10)
        create_button(btn_frame, text="توقع السعر الآن", command=self.predict, bg=ACCENT_COLOR).pack()
        
        # Labels for displaying results
        results_container = tk.Frame(self.pred_frame, bg="white")
        results_container.pack(fill="both", expand=True, pady=10)
        
        self.result_best_lbl = tk.Label(results_container, text="", font=("Arial", 22, "bold"), bg="white", fg=BTN_COLOR)
        self.result_best_lbl.pack(pady=5)
        
        self.result_others_lbl = tk.Label(results_container, text="", font=("Arial", 12, "bold"), bg="white", fg="#e74c3c", justify="center")
        self.result_others_lbl.pack(pady=5)

    def update_models(self, event=None):
        selected_brand = self.inputs['brand'].get()
        if selected_brand in brand_models_map:
            models_for_brand = brand_models_map[selected_brand]
            self.inputs['model']['values'] = models_for_brand
            if models_for_brand:
                self.inputs['model'].current(0)
            else:
                self.inputs['model'].set('')

    def run_evaluations_thread(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.best_lbl.config(text="جاري تقييم وتدريب الخوارزميات... يرجى الانتظار", fg=ACCENT_COLOR)
        threading.Thread(target=self.run_evaluations, daemon=True).start()
        
    def run_evaluations(self):
        try:
            dataset = pd.read_csv("LaptopPriceDZ.csv")
            dataset['price_dzd'] = dataset['price_dzd'].astype(str).str.replace(',', '').astype(float)
            
            self.X = dataset.drop('price_dzd', axis=1)
            self.y = dataset['price_dzd']
            
            categorical_cols = self.X.select_dtypes(include=['object', 'string']).columns.tolist()
            numeric_cols = self.X.select_dtypes(exclude=['object', 'string']).columns.tolist()
            
            preprocessor = ColumnTransformer(
                transformers=[
                    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
                    ('num', 'passthrough', numeric_cols)
                ]
            )
            
            models = [
                ('Linear Regression', LinearRegression()),
                ('KNN', KNeighborsRegressor()),
                ('Decision Tree', DecisionTreeRegressor(random_state=42)),
                ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42)),
                ('SVR', SVR(gamma='auto'))
            ]
            
            best_rmse = float('inf')
            self.best_model_name = ""
            self.trained_pipelines = {}
            
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            
            for name, model in models:
                pipeline = Pipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('regressor', model)
                ])
                cv_scores = cross_val_score(pipeline, self.X, self.y, cv=kf, scoring='neg_mean_squared_error')
                rmse = np.sqrt(-cv_scores).mean()
                
                self.tree.insert('', tk.END, values=(name, f"{rmse:,.2f} DZD"))
                
                # Fit pipeline on full dataset to be ready for prediction
                pipeline.fit(self.X, self.y)
                self.trained_pipelines[name] = pipeline
                
                if rmse < best_rmse:
                    best_rmse = rmse
                    self.best_model_name = name
            
            self.best_lbl.config(text=f"الخوارزمية الأفضل هي: {self.best_model_name}\n(بنسبة خطأ RMSE: {best_rmse:,.2f} دينار)", fg=BTN_COLOR)
            
        except Exception as e:
            self.best_lbl.config(text=f"حدث خطأ: {str(e)}", fg="red")

    def predict(self):
        if not self.trained_pipelines:
            messagebox.showerror("خطأ", "يرجى تشغيل تقييم الخوارزميات أولاً لتدريب النماذج.")
            return
            
        try:
            input_data = {}
            for field, combo in self.inputs.items():
                val = combo.get().strip()
                if not val:
                    raise ValueError(f"الحقل '{field}' فارغ")
                
                numeric_cols = self.X.select_dtypes(exclude=['object', 'string']).columns.tolist()
                if field in numeric_cols:
                    try:
                        input_data[field] = [float(val)]
                    except ValueError:
                        raise ValueError(f"الحقل '{field}' يجب أن يكون رقماً.")
                else:
                    input_data[field] = [val]
                    
            df_input = pd.DataFrame(input_data)
            
            # Prediction from the best model
            best_pred = self.trained_pipelines[self.best_model_name].predict(df_input)[0]
            self.result_best_lbl.config(text=f"السعر المتوقع الأفضل ({self.best_model_name}):\n {best_pred:,.2f} د.ج")
            
            # Predictions from other models
            others_text = "توقعات الخوارزميات الأخرى:\n"
            for name, pipe in self.trained_pipelines.items():
                if name != self.best_model_name:
                    pred = pipe.predict(df_input)[0]
                    others_text += f"{name}: {pred:,.2f} د.ج\n"
                    
            self.result_others_lbl.config(text=others_text)
            
        except Exception as e:
            messagebox.showerror("خطأ في التوقع", f"فشل التوقع: {str(e)}")

if __name__ == "__main__":
    app = LaptopApp()
    app.mainloop()
