import tkinter as tk
from tkinter import ttk, messagebox
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
import threading

DB_FILE = 'users.db'

# Theme colors
BG_COLOR = "#f4f6f9"
PRIMARY_COLOR = "#8e44ad" # Purple theme for Iris
ACCENT_COLOR = "#9b59b6"
BTN_COLOR = "#27ae60" # Green for best score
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

class IrisApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("نظام الذكاء الاصطناعي لتصنيف زهور السوسن (Iris)")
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
        
        tk.Label(header, text="نظام تصنيف زهور السوسن (Iris)", font=("Arial", 18, "bold"), bg=PRIMARY_COLOR, fg="white").pack(side="right", padx=20)
        tk.Button(header, text="تسجيل الخروج", command=lambda: controller.show_frame("LoginPage"), bg="#e74c3c", fg="white", font=("Arial", 11, "bold"), relief="flat", cursor="hand2", padx=15, pady=5).pack(side="left", padx=20)
        
        # Notebook setup
        notebook = ttk.Notebook(self)
        notebook.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Evaluation Tab
        self.eval_frame = tk.Frame(notebook, bg="white")
        notebook.add(self.eval_frame, text="تقييم الخوارزميات (Evaluation)")
        
        # Prediction Tab
        self.pred_frame = tk.Frame(notebook, bg="white")
        notebook.add(self.pred_frame, text="توقع الصنف (Prediction)")
        
        self.setup_eval_tab()
        self.setup_pred_tab()

    def setup_eval_tab(self):
        top_frame = tk.Frame(self.eval_frame, bg="white")
        top_frame.pack(fill="x", pady=20)
        
        create_button(top_frame, text="بدء تقييم وتدريب الخوارزميات", command=self.run_evaluations_thread, bg=ACCENT_COLOR).pack()
        
        columns = ("Model", "Accuracy")
        self.tree = ttk.Treeview(self.eval_frame, columns=columns, show='headings')
        self.tree.heading("Model", text="اسم الخوارزمية (Model)")
        self.tree.heading("Accuracy", text="نسبة الدقة Accuracy (الأعلى هو الأفضل)")
        self.tree.pack(fill='both', expand=True, padx=50, pady=10)
        
        self.best_lbl = tk.Label(self.eval_frame, text="أفضل خوارزمية: لم يتم التقييم بعد", font=("Arial", 16, "bold"), bg="white", fg=TEXT_COLOR)
        self.best_lbl.pack(pady=20)
        
    def setup_pred_tab(self):
        # Arabic labels dictionary for Iris features
        field_labels = {
            'sepal_length': 'طول السبلة (Sepal Length):',
            'sepal_width': 'عرض السبلة (Sepal Width):',
            'petal_length': 'طول البتلة (Petal Length):',
            'petal_width': 'عرض البتلة (Petal Width):'
        }
        
        fields = list(field_labels.keys())
        self.inputs = {}
        
        input_container = tk.Frame(self.pred_frame, bg="white")
        input_container.pack(pady=30)
        
        # Grid layout Right-to-Left
        for i, field in enumerate(fields):
            row = i // 2
            col = (i % 2) * 2
            
            # Label (on the right)
            tk.Label(input_container, text=field_labels[field], font=FONT_LABEL, bg="white", fg=TEXT_COLOR).grid(row=row, column=col+1, padx=(10, 30), pady=20, sticky='e')
            
            # Entry for numeric input
            entry = tk.Entry(input_container, font=FONT_ENTRY, justify="center", width=20, bg="#f8f9fa", relief="solid")
            entry.grid(row=row, column=col, padx=10, pady=20, sticky='w', ipady=5)
            self.inputs[field] = entry
            
        btn_frame = tk.Frame(self.pred_frame, bg="white")
        btn_frame.pack(fill="x", pady=10)
        create_button(btn_frame, text="توقع الصنف الآن", command=self.predict, bg=ACCENT_COLOR).pack()
        
        # Labels for displaying results
        results_container = tk.Frame(self.pred_frame, bg="white")
        results_container.pack(fill="both", expand=True, pady=10)
        
        self.result_best_lbl = tk.Label(results_container, text="", font=("Arial", 22, "bold"), bg="white", fg=BTN_COLOR)
        self.result_best_lbl.pack(pady=5)
        
        self.result_others_lbl = tk.Label(results_container, text="", font=("Arial", 12, "bold"), bg="white", fg="#e74c3c", justify="center")
        self.result_others_lbl.pack(pady=5)

    def run_evaluations_thread(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.best_lbl.config(text="جاري تقييم الخوارزميات... يرجى الانتظار", fg=ACCENT_COLOR)
        threading.Thread(target=self.run_evaluations, daemon=True).start()
        
    def run_evaluations(self):
        try:
            dataset = pd.read_csv("iris.csv")
            
            self.X = dataset.drop('species', axis=1)
            self.y = dataset['species']
            
            # Since all features are numeric, we just use StandardScaler
            preprocessor = StandardScaler()
            
            models = [
                ('Logistic Regression', LogisticRegression(max_iter=200)),
                ('KNN', KNeighborsClassifier()),
                ('Decision Tree', DecisionTreeClassifier(random_state=42)),
                ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42)),
                ('SVC', SVC(gamma='auto'))
            ]
            
            best_accuracy = -1
            self.best_model_name = ""
            self.trained_pipelines = {}
            
            # Using StratifiedKFold for classification
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            
            for name, model in models:
                pipeline = Pipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('classifier', model)
                ])
                cv_scores = cross_val_score(pipeline, self.X, self.y, cv=cv, scoring='accuracy')
                accuracy = cv_scores.mean()
                
                # Show accuracy as percentage
                self.tree.insert('', tk.END, values=(name, f"{accuracy*100:.2f}%"))
                
                # Fit pipeline on full dataset to be ready for prediction
                pipeline.fit(self.X, self.y)
                self.trained_pipelines[name] = pipeline
                
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    self.best_model_name = name
            
            self.best_lbl.config(text=f"الخوارزمية الأفضل هي: {self.best_model_name}\n(بدقة: {best_accuracy*100:.2f}%)", fg=BTN_COLOR)
            
        except Exception as e:
            self.best_lbl.config(text=f"حدث خطأ: {str(e)}", fg="red")

    def predict(self):
        if not self.trained_pipelines:
            messagebox.showerror("خطأ", "يرجى تشغيل تقييم الخوارزميات أولاً لتدريب النماذج.")
            return
            
        try:
            input_data = {}
            for field, entry in self.inputs.items():
                val = entry.get().strip()
                if not val:
                    raise ValueError(f"الحقل '{field}' فارغ")
                
                try:
                    input_data[field] = [float(val)]
                except ValueError:
                    raise ValueError(f"الحقل '{field}' يجب أن يكون رقماً.")
                    
            df_input = pd.DataFrame(input_data)
            
            # Prediction from the best model
            best_pred = self.trained_pipelines[self.best_model_name].predict(df_input)[0]
            self.result_best_lbl.config(text=f"الصنف المتوقع الأفضل ({self.best_model_name}):\n {best_pred}")
            
            # Predictions from other models
            others_text = "توقعات الخوارزميات الأخرى:\n"
            for name, pipe in self.trained_pipelines.items():
                if name != self.best_model_name:
                    pred = pipe.predict(df_input)[0]
                    others_text += f"{name}: {pred}\n"
                    
            self.result_others_lbl.config(text=others_text)
            
        except Exception as e:
            messagebox.showerror("خطأ في التوقع", f"فشل التوقع: {str(e)}")

if __name__ == "__main__":
    app = IrisApp()
    app.mainloop()
