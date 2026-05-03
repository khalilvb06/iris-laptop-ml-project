import tkinter as tk
from tkinter import ttk, messagebox
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
import threading

DB_FILE = 'users.db'

# Theme colors
BG_COLOR = "#f5f6fa"
PRIMARY_COLOR = "#2f3640"
ACCENT_COLOR = "#00a8ff"
BTN_COLOR = "#4cd137"
BTN_FG = "white"
TEXT_COLOR = "#353b48"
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

try:
    df = pd.read_csv("cars.csv")
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
        
    options = {
        'marque': sorted(df['marque'].dropna().astype(str).unique().tolist()),
        'modele': sorted(df['modele'].dropna().astype(str).unique().tolist()),
        'annee': sorted(df['annee'].dropna().astype(str).unique().tolist(), reverse=True),
        'kilometrage': ['0', '10000', '20000', '50000', '100000', '150000'],
        'energie': sorted(df['energie'].dropna().astype(str).unique().tolist()),
        'boite': sorted(df['boite'].dropna().astype(str).unique().tolist()),
        'finition': sorted(df['finition'].dropna().astype(str).unique().tolist()),
        'region': sorted(df['region'].dropna().astype(str).unique().tolist())
    }
    
    marque_modeles_map = {}
    for marque in options['marque']:
        marque_modeles_map[marque] = sorted(df[df['marque'] == marque]['modele'].dropna().astype(str).unique().tolist())
except:
    options = {}
    marque_modeles_map = {}

class ScrollableFrame(tk.Frame):
    def __init__(self, parent, bg_color):
        super().__init__(parent, bg=bg_color)
        self.canvas = tk.Canvas(self, bg=bg_color, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg=bg_color)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            )
        )

        self.canvas_window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.canvas.bind('<Configure>', self.on_canvas_configure)
        
        self.canvas.bind('<Enter>', self._bind_mousewheel)
        self.canvas.bind('<Leave>', self._unbind_mousewheel)

    def on_canvas_configure(self, event):
        self.canvas.itemconfig(self.canvas_window, width=event.width)

    def _bind_mousewheel(self, event):
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_mousewheel(self, event):
        self.canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")

class CarsApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🚗 نظام توقع أسعار السيارات 🚙")
        self.geometry("950x800")
        self.minsize(800, 600) # Ensure responsiveness
        self.configure(bg=BG_COLOR)
        
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TNotebook", background=BG_COLOR)
        style.configure("TNotebook.Tab", font=("Arial", 12, "bold"), padding=[15, 5])
        style.configure("Treeview.Heading", font=("Arial", 11, "bold"), background=PRIMARY_COLOR, foreground="white")
        style.configure("Treeview", font=("Arial", 11), rowheight=30)
        
        init_db()
        
        self.container = tk.Frame(self, bg=BG_COLOR)
        self.container.pack(fill="both", expand=True)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)
        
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
        
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(2, weight=1)
        
        inner = tk.Frame(self, bg="white", padx=50, pady=50, relief="flat")
        inner.grid(row=1, column=1)
        
        tk.Label(inner, text="تسجيل الدخول 🏎️", font=FONT_TITLE, bg="white", fg=PRIMARY_COLOR).pack(pady=(0, 30))
        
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
        
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(2, weight=1)
        
        inner = tk.Frame(self, bg="white", padx=50, pady=50, relief="flat")
        inner.grid(row=1, column=1)
        
        tk.Label(inner, text="إنشاء حساب جديد 🏎️", font=FONT_TITLE, bg="white", fg=PRIMARY_COLOR).pack(pady=(0, 30))
        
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
        
        tk.Label(header, text="🚗 نظام الذكاء الاصطناعي لتوقع أسعار السيارات 🏎️", font=("Arial", 18, "bold"), bg=PRIMARY_COLOR, fg="white").pack(side="right", padx=20)
        tk.Button(header, text="تسجيل الخروج", command=lambda: controller.show_frame("LoginPage"), bg="#e74c3c", fg="white", font=("Arial", 11, "bold"), relief="flat", cursor="hand2", padx=15, pady=5).pack(side="left", padx=20)
        
        notebook = ttk.Notebook(self)
        notebook.pack(fill='both', expand=True, padx=20, pady=20)
        
        self.eval_scroll_tab = ScrollableFrame(notebook, bg_color="white")
        notebook.add(self.eval_scroll_tab, text="تقييم الخوارزميات 📊")
        self.eval_frame = self.eval_scroll_tab.scrollable_frame
        
        # Use ScrollableFrame for Prediction Tab to make it scrollable and responsive
        self.pred_scroll_tab = ScrollableFrame(notebook, bg_color="white")
        notebook.add(self.pred_scroll_tab, text="توقع سعر السيارة 💶")
        self.pred_frame = self.pred_scroll_tab.scrollable_frame
        
        self.setup_eval_tab()
        self.setup_pred_tab()

    def setup_eval_tab(self):
        top_frame = tk.Frame(self.eval_frame, bg="white")
        top_frame.pack(fill="x", pady=20)
        
        create_button(top_frame, text="بدء تقييم وتدريب الخوارزميات 🏁", command=self.run_evaluations_thread, bg=ACCENT_COLOR).pack()
        
        columns = ("Model", "RMSE_MAE")
        self.tree = ttk.Treeview(self.eval_frame, columns=columns, show='headings', height=8)
        self.tree.heading("Model", text="اسم الخوارزمية (Model)")
        self.tree.heading("RMSE_MAE", text="الأخطاء (RMSE | MAE)")
        
        self.tree.column("Model", width=250, anchor="center")
        self.tree.column("RMSE_MAE", width=450, anchor="center")
        self.tree.pack(fill='x', padx=50, pady=10)
        
        self.best_lbl = tk.Label(self.eval_frame, text="أفضل خوارزمية: لم يتم التقييم بعد ⛔", font=("Arial", 13, "bold"), bg="white", fg=TEXT_COLOR, justify="center")
        self.best_lbl.pack(pady=20)
        
    def setup_pred_tab(self):
        field_labels = {
            'marque': 'الماركة (Brand):',
            'modele': 'الموديل (Model):',
            'annee': 'سنة الصنع (Year):',
            'kilometrage': 'المسافة المقطوعة (Km):',
            'energie': 'نوع الوقود (Energy):',
            'boite': 'ناقل الحركة (Transmission):',
            'finition': 'النسخة/اللمسات (Trim):',
            'region': 'المنطقة (Region):'
        }
        
        fields = list(field_labels.keys())
        self.inputs = {}
        
        input_container = tk.Frame(self.pred_frame, bg="white")
        input_container.pack(fill="x", pady=10, padx=20)
        
        # Responsive grid configuration
        input_container.grid_columnconfigure(0, weight=1)
        input_container.grid_columnconfigure(1, weight=1)
        input_container.grid_columnconfigure(2, weight=1)
        input_container.grid_columnconfigure(3, weight=1)
        
        for i, field in enumerate(fields):
            row = i // 2
            col = (i % 2) * 2
            
            tk.Label(input_container, text=field_labels[field], font=FONT_LABEL, bg="white", fg=TEXT_COLOR).grid(row=row, column=col+1, padx=(5, 10), pady=10, sticky='e')
            
            if field == 'kilometrage':
                combo = ttk.Combobox(input_container, values=options.get(field, []), font=FONT_ENTRY, justify="center", width=20)
            else:
                combo = ttk.Combobox(input_container, values=options.get(field, []), font=FONT_ENTRY, justify="center", state="readonly", width=20)
                
            combo.grid(row=row, column=col, padx=10, pady=10, sticky='ew')
            if options.get(field) and field != 'kilometrage':
                combo.current(0)
            self.inputs[field] = combo
            
        self.inputs['marque'].bind("<<ComboboxSelected>>", self.update_modeles)
        self.inputs['modele'].bind("<<ComboboxSelected>>", self.update_features)
            
        btn_frame = tk.Frame(self.pred_frame, bg="white")
        btn_frame.pack(fill="x", pady=5)
        create_button(btn_frame, text="توقع سعر السيارة الآن 🏁", command=self.predict, bg=ACCENT_COLOR).pack()
        
        results_container = tk.Frame(self.pred_frame, bg="white")
        results_container.pack(fill="x", pady=5)
        
        self.result_best_lbl = tk.Label(results_container, text="", font=("Arial", 20, "bold"), bg="white", fg=BTN_COLOR)
        self.result_best_lbl.pack(pady=5)
        
        self.result_others_lbl = tk.Label(results_container, text="", font=("Arial", 11, "bold"), bg="white", fg="#e74c3c", justify="center")
        self.result_others_lbl.pack(pady=5)

        table_frame = tk.Frame(self.pred_frame, bg="white")
        table_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        columns = ("algo", "params", "metrics")
        self.algo_tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=6)
        self.algo_tree.heading("algo", text="Nom de l'algo")
        self.algo_tree.heading("params", text="Paramètres")
        self.algo_tree.heading("metrics", text="R² & RMSE")
        
        self.algo_tree.column("algo", width=120, anchor="center")
        self.algo_tree.column("params", width=300, anchor="w")
        self.algo_tree.column("metrics", width=330, anchor="center")
        self.algo_tree.pack(fill="both", expand=True)

    def update_modeles(self, event=None):
        selected_marque = self.inputs['marque'].get()
        if selected_marque in marque_modeles_map:
            modeles_for_marque = marque_modeles_map[selected_marque]
            self.inputs['modele']['values'] = modeles_for_marque
            if modeles_for_marque:
                self.inputs['modele'].current(0)
            else:
                self.inputs['modele'].set('')
            self.update_features()

    def update_features(self, event=None):
        selected_modele = self.inputs['modele'].get()
        if not selected_modele:
            return
            
        try:
            df_filtered = df[df['modele'] == selected_modele]
            if not df_filtered.empty:
                # Update finition
                finitions = sorted(df_filtered['finition'].dropna().astype(str).unique().tolist())
                self.inputs['finition']['values'] = finitions
                if finitions and self.inputs['finition'].get() not in finitions:
                    self.inputs['finition'].current(0)
                
                # Update energie
                energies = sorted(df_filtered['energie'].dropna().astype(str).unique().tolist())
                self.inputs['energie']['values'] = energies
                if energies and self.inputs['energie'].get() not in energies:
                    self.inputs['energie'].current(0)
                    
                # Update boite
                boites = sorted(df_filtered['boite'].dropna().astype(str).unique().tolist())
                self.inputs['boite']['values'] = boites
                if boites and self.inputs['boite'].get() not in boites:
                    self.inputs['boite'].current(0)
        except Exception as e:
            pass

    def run_evaluations_thread(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        for item in self.algo_tree.get_children():
            self.algo_tree.delete(item)
            
        self.best_lbl.config(text="جاري تقييم وتدريب الخوارزميات... يرجى الانتظار ⏳", fg=ACCENT_COLOR)
        threading.Thread(target=self.run_evaluations, daemon=True).start()
        
    def run_evaluations(self):
        try:
            dataset = pd.read_csv("cars.csv")
            
            if 'id' in dataset.columns:
                dataset = dataset.drop('id', axis=1)
                
            if dataset['prix_euro'].dtype == 'object' or dataset['prix_euro'].dtype == 'string':
                dataset['prix_euro'] = dataset['prix_euro'].astype(str).str.replace(',', '').astype(float)
            
            self.X = dataset.drop('prix_euro', axis=1)
            self.y = dataset['prix_euro']
            
            categorical_cols = self.X.select_dtypes(include=['object', 'string']).columns.tolist()
            numeric_cols = self.X.select_dtypes(exclude=['object', 'string']).columns.tolist()
            
            preprocessor = ColumnTransformer(
                transformers=[
                    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
                    ('num', StandardScaler(), numeric_cols)
                ]
            )
            
            models = [
                ('Linear Regression', LinearRegression()),
                ('KNN', KNeighborsRegressor()),
                ('Decision Tree', DecisionTreeRegressor(random_state=42)),
                ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42)),
                ('SVR', TransformedTargetRegressor(regressor=SVR(gamma='auto'), transformer=StandardScaler()))
            ]
            
            params_dict = {
                'Linear Regression': "fit_intercept=True",
                'KNN': "n_neighbors=5, weights='uniform'",
                'Decision Tree': "random_state=42",
                'Random Forest': "n_estimators=100, random_state=42",
                'SVR': "C=1.0, gamma='auto', kernel='rbf'"
            }
            
            best_score = float('inf')
            best_rmse_val = 0
            best_mae_val = 0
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
                
                cv_mae_scores = cross_val_score(pipeline, self.X, self.y, cv=kf, scoring='neg_mean_absolute_error')
                mae = -cv_mae_scores.mean()
                
                # Compute R2 for "Accuracy" display
                cv_r2 = cross_val_score(pipeline, self.X, self.y, cv=kf, scoring='r2')
                r2_accuracy = max(0, cv_r2.mean() * 100) # prevent negative percentages
                
                self.tree.insert('', tk.END, values=(name, f"RMSE: {rmse:,.0f} € | MAE: {mae:,.0f} €"))
                
                # Insert into the new bottom table
                metrics_text = f"R²: {r2_accuracy:.2f}% | RMSE: {rmse:,.0f} € | MAE: {mae:,.0f} €"
                self.algo_tree.insert('', tk.END, values=(name, params_dict[name], metrics_text))
                
                # Fit pipeline on full dataset to be ready for prediction
                pipeline.fit(self.X, self.y)
                self.trained_pipelines[name] = pipeline
                
                combined_error = rmse + mae
                if combined_error < best_score:
                    best_score = combined_error
                    self.best_model_name = name
                    best_rmse_val = rmse
                    best_mae_val = mae
            
            self.best_lbl.config(text=f"الخوارزمية الأفضل هي: {self.best_model_name} 🏆\n(بأقل نسبة خطأ مشتركة RMSE: {best_rmse_val:,.0f} € و MAE: {best_mae_val:,.0f} €)", fg=BTN_COLOR)
            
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
            best_pred_euro = self.trained_pipelines[self.best_model_name].predict(df_input)[0]
            best_pred_dzd = best_pred_euro * 280
            
            self.result_best_lbl.config(text=f"السعر المتوقع (الأفضل - {self.best_model_name}):\n💶 {best_pred_euro:,.2f} الأورو | 🇩🇿 {best_pred_dzd:,.2f} دينار")
            
            # Predictions from other models
            others_text = "توقعات الخوارزميات الأخرى:\n"
            for name, pipe in self.trained_pipelines.items():
                if name != self.best_model_name:
                    pred_euro = pipe.predict(df_input)[0]
                    pred_dzd = pred_euro * 280
                    others_text += f"🚙 {name}: 💶 {pred_euro:,.2f} الأورو | 🇩🇿 {pred_dzd:,.2f} دينار\n"
                    
            self.result_others_lbl.config(text=others_text)
            
        except Exception as e:
            messagebox.showerror("خطأ في التوقع", f"فشل التوقع: {str(e)}")

if __name__ == "__main__":
    app = CarsApp()
    app.mainloop()
