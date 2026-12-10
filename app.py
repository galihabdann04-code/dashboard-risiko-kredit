"""Dashboard Prediksi Risiko Kredit (Logistic Regression + Gradio).
Jalankan: python app.py  (butuh data/credit_risk_dataset.csv dari Kaggle)
"""


import gradio as gr
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_score, recall_score)


data = pd.read_csv("data/credit_risk_dataset.csv")
print("Ukuran awal:", data.shape)
print("Nilai kosong per kolom:\n", data.isna().sum()[data.isna().sum() > 0])
print("Baris duplikat:", data.duplicated().sum())

data = data.drop_duplicates()
data = data[(data["person_age"] <= 100) &
            ((data["person_emp_length"] <= 60) | data["person_emp_length"].isna())]
data = data.reset_index(drop=True)

print("\nUkuran setelah dibersihkan:", data.shape)
print(data["loan_status"].value_counts().rename({0: "Lancar", 1: "Gagal bayar"}))



NUM = ["person_age", "person_income", "person_emp_length", "loan_amnt", "loan_int_rate",
       "loan_percent_income", "cb_person_cred_hist_length"]
CAT = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
FITUR = NUM + CAT

X = data[FITUR]
y = data["loan_status"]        # 1 = gagal bayar, 0 = lancar

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

pra_proses = ColumnTransformer([
    # angka: isi kosong dengan median, lalu standarisasi
    ("num", Pipeline([("isi", SimpleImputer(strategy="median")),
                      ("skala", StandardScaler())]), NUM),
    # kategori: ubah jadi one-hot
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
])
model = Pipeline([
    ("pra", pra_proses),
    ("lr", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)

proba_test = model.predict_proba(X_test)[:, 1]
pred_test = (proba_test >= 0.5).astype(int)
AKURASI = accuracy_score(y_test, pred_test)
AUC = roc_auc_score(y_test, proba_test)
PRESISI = precision_score(y_test, pred_test)
RECALL = recall_score(y_test, pred_test)
LAPORAN = classification_report(y_test, pred_test, target_names=["Lancar", "Gagal bayar"])
print(f"Akurasi: {AKURASI:.2%} | ROC-AUC: {AUC:.3f}")
print(LAPORAN)

# Contoh file untuk mencoba tab prediksi CSV
X_test.head(25).to_csv("contoh_pengajuan.csv", index=False)


pra = model.named_steps["pra"]
lr = model.named_steps["lr"]
ohe = pra.named_transformers_["cat"]

NAMA_KOLOM, ASAL = [], []
for f in NUM:
    NAMA_KOLOM.append(f); ASAL.append(f)
for f, kats in zip(CAT, ohe.categories_):
    for k in kats:
        NAMA_KOLOM.append(f"{f} = {k}"); ASAL.append(f)

KOEF = pd.Series(lr.coef_[0], index=NAMA_KOLOM)

# Profil "peminjam rata-rata" di data latih, dipakai sebagai pembanding saat menjelaskan prediksi
Z_RATA = np.asarray(pra.transform(X_train).mean(axis=0)).ravel()


PILIHAN = {
    "person_home_ownership": [("Sewa", "RENT"), ("Milik sendiri", "OWN"),
                              ("KPR / masih mencicil", "MORTGAGE"), ("Lainnya", "OTHER")],
    "loan_intent": [("Pendidikan", "EDUCATION"), ("Kesehatan", "MEDICAL"),
                    ("Modal usaha", "VENTURE"), ("Keperluan pribadi", "PERSONAL"),
                    ("Renovasi rumah", "HOMEIMPROVEMENT"),
                    ("Pelunasan utang lain", "DEBTCONSOLIDATION")],
    "loan_grade": [(g, g) for g in "ABCDEFG"],
    "cb_person_default_on_file": [("Tidak", "N"), ("Ya", "Y")],
}
LABEL_NILAI = {f: {v: k for k, v in p} for f, p in PILIHAN.items()}

NAMA_ID = {
    "person_age": "Usia",
    "person_income": "Pendapatan tahunan ($)",
    "person_emp_length": "Lama bekerja (tahun)",
    "loan_amnt": "Jumlah pinjaman ($)",
    "loan_int_rate": "Suku bunga (%)",
    "loan_percent_income": "Rasio pinjaman / pendapatan",
    "cb_person_cred_hist_length": "Panjang riwayat kredit (tahun)",
    "person_home_ownership": "Status tempat tinggal",
    "loan_intent": "Tujuan pinjaman",
    "loan_grade": "Grade pinjaman",
    "cb_person_default_on_file": "Pernah gagal bayar sebelumnya",
}


BIRU, ORANYE, NAVY, ABU = "#2563EB", "#EA580C", "#0F172A", "#64748B"
WARNA = {"Lancar": BIRU, "Gagal bayar": ORANYE}
FONT = "Plus Jakarta Sans, Inter, sans-serif"


def gaya(fig, judul, tinggi=360):
    fig.update_layout(
        title=dict(text=f"<b>{judul}</b>", x=0.02, font=dict(size=15, color=NAVY)),
        template="plotly_white", height=tinggi, font=dict(family=FONT, color="#334155"),
        margin=dict(l=20, r=20, t=55, b=20), paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
        hoverlabel=dict(font_family=FONT),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#EEF2F7")
    return fig


data_plot = data.assign(Status=data["loan_status"].map({0: "Lancar", 1: "Gagal bayar"}))


def gambar_proporsi():
    v = data_plot["Status"].value_counts()
    fig = go.Figure(go.Pie(labels=v.index, values=v.values, hole=0.62, sort=False,
                           marker=dict(colors=[WARNA[i] for i in v.index],
                                       line=dict(color="white", width=3)),
                           textinfo="percent", hovertemplate="%{label}: %{value:,} pinjaman<extra></extra>"))
    fig.add_annotation(text=f"<b>{len(data):,}</b><br>pinjaman", showarrow=False,
                       font=dict(size=16, color=NAVY))
    gaya(fig, "Komposisi status pinjaman", tinggi=430)
    fig.update_layout(legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center", yanchor="top"))
    return fig


def gambar_default_per(kolom):
    t = data.groupby(kolom)["loan_status"].agg(["mean", "size"]).reset_index()
    t["label"] = t[kolom].map(LABEL_NILAI[kolom])
    if kolom != "loan_grade":
        t = t.sort_values("mean", ascending=False)
    fig = go.Figure(go.Bar(
        x=t["label"], y=t["mean"], marker_color=ORANYE, marker_cornerradius=6,
        text=[f"{m:.0%}" for m in t["mean"]], textposition="outside",
        customdata=t["size"],
        hovertemplate="%{x}<br>Tingkat gagal bayar: %{y:.1%}<br>Jumlah: %{customdata:,}<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", range=[0, t["mean"].max() * 1.18])
    return gaya(fig, f"Tingkat gagal bayar per {NAMA_ID[kolom].lower()}")


def gambar_distribusi(kolom):
    batas = data[kolom].quantile(0.99)       # potong 1% nilai ekstrem agar grafik terbaca
    d = data_plot[data_plot[kolom] <= batas]
    fig = px.histogram(d, x=kolom, color="Status", nbins=40, histnorm="percent",
                       barmode="overlay", opacity=0.65, color_discrete_map=WARNA,
                       labels={kolom: NAMA_ID[kolom], "Status": ""})
    fig.update_yaxes(title="% dalam kelompoknya")
    return gaya(fig, f"Sebaran {NAMA_ID[kolom].lower()}")


def gambar_confusion_matrix():
    cm = confusion_matrix(y_test, pred_test)
    lbl = ["Lancar", "Gagal bayar"]
    fig = go.Figure(go.Heatmap(z=cm, x=lbl, y=lbl, colorscale=[[0, "#EFF6FF"], [1, BIRU]],
                               showscale=False, text=cm, texttemplate="<b>%{text:,}</b>",
                               textfont=dict(size=18),
                               hovertemplate="Aktual %{y}, prediksi %{x}: %{z:,}<extra></extra>"))
    fig.update_xaxes(title="Prediksi", side="bottom")
    fig.update_yaxes(title="Aktual", autorange="reversed", gridcolor="white")
    return gaya(fig, "Confusion matrix (data uji)")


def gambar_roc():
    fpr, tpr, _ = roc_curve(y_test, proba_test)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, fill="tozeroy", fillcolor="rgba(37,99,235,0.12)",
                             line=dict(color=BIRU, width=3), name=f"Model (AUC {AUC:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=ABU, dash="dash"),
                             name="Tebakan acak"))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.02])
    return gaya(fig, "Kurva ROC")


def label_koef(nama):
    if " = " not in nama:
        return NAMA_ID[nama]
    f, v = nama.split(" = ")
    return f"{NAMA_ID[f]}: {LABEL_NILAI[f].get(v, v)}"


def gambar_koefisien():
    top = KOEF.reindex(KOEF.abs().sort_values(ascending=False).index).head(15).sort_values()
    fig = go.Figure(go.Bar(
        x=top.values, y=[label_koef(n) for n in top.index], orientation="h",
        marker_color=[ORANYE if v > 0 else BIRU for v in top.values], marker_cornerradius=4,
        hovertemplate="%{y}<br>Koefisien: %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0, line_color=ABU, line_width=1)
    fig.update_xaxes(title="← menurunkan risiko   ·   menaikkan risiko →", gridcolor="#EEF2F7")
    return gaya(fig, "15 faktor paling berpengaruh pada model", tinggi=480)


def jelaskan(baris):
    """Kontribusi tiap fitur dibanding peminjam rata-rata = (nilai - rata-rata) x koefisien."""
    z = pra.transform(baris)
    z = z.toarray()[0] if hasattr(z, "toarray") else np.asarray(z)[0]
    return pd.Series((z - Z_RATA) * lr.coef_[0], index=ASAL).groupby(level=0).sum().sort_values()


def kartu_hasil(proba, ambang, rasio, naik, turun):
    tinggi = proba >= ambang
    warna = ORANYE if tinggi else BIRU
    status = "Risiko tinggi" if tinggi else "Risiko rendah"
    saran = ("Disarankan <b>ditolak atau ditinjau ulang</b>. Opsi: kurangi jumlah pinjaman, "
             "minta jaminan, atau perpendek tenor." if tinggi
             else "Disarankan <b>disetujui</b> sesuai prosedur standar.")
    ikon = "⚠️" if tinggi else "✅"
    chip = lambda items, kelas: "".join(f'<span class="chip {kelas}">{NAMA_ID[i]}</span>'
                                        for i in items) or '<span class="chip">-</span>'
    return f'''
    <div class="hasil-card" style="border-top:6px solid {warna}">
      <div class="hasil-status" style="color:{warna}">{ikon} {status}</div>
      <div class="hasil-angka">{proba:.1%}</div>
      <div class="hasil-sub">peluang gagal bayar · ambang keputusan {ambang:.0%}</div>
      <div class="gauge"><div class="gauge-isi" style="width:{proba*100:.1f}%;background:{warna}"></div>
        <div class="gauge-ambang" style="left:{ambang*100:.0f}%"></div></div>
      <p class="hasil-saran">{saran}</p>
      <p class="hasil-sub">Rasio pinjaman terhadap pendapatan: <b>{rasio:.0%}</b></p>
      <div class="faktor"><div class="faktor-judul">Menaikkan risiko</div>{chip(naik, "chip-naik")}</div>
      <div class="faktor"><div class="faktor-judul">Menurunkan risiko</div>{chip(turun, "chip-turun")}</div>
    </div>'''


def prediksi_satu(ambang, age, income, emp_length, amnt, int_rate, hist_len,
                  home, intent, grade, default_file):
    if not income or income <= 0:
        raise gr.Error("Pendapatan tahunan harus lebih dari 0.")
    if not amnt or amnt <= 0:
        raise gr.Error("Jumlah pinjaman harus lebih dari 0.")
    rasio = amnt / income      # dihitung otomatis, sama seperti di dataset
    baris = pd.DataFrame([{
        "person_age": age, "person_income": income, "person_emp_length": emp_length,
        "loan_amnt": amnt, "loan_int_rate": int_rate, "loan_percent_income": round(rasio, 2),
        "cb_person_cred_hist_length": hist_len, "person_home_ownership": home,
        "loan_intent": intent, "loan_grade": grade, "cb_person_default_on_file": default_file,
    }])[FITUR]
    proba = float(model.predict_proba(baris)[0, 1])

    k = jelaskan(baris)
    naik = k[k > 0.05].sort_values(ascending=False).head(3).index
    turun = k[k < -0.05].head(3).index

    fig = go.Figure(go.Bar(
        x=k.values, y=[NAMA_ID[f] for f in k.index], orientation="h",
        marker_color=[ORANYE if v > 0 else BIRU for v in k.values], marker_cornerradius=4,
        hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    fig.add_vline(x=0, line_color=ABU, line_width=1)
    fig.update_xaxes(title="← menurunkan risiko   ·   menaikkan risiko →", gridcolor="#EEF2F7")
    gaya(fig, "Mengapa skornya begini? (dibanding peminjam rata-rata)", tinggi=420)

    return kartu_hasil(proba, ambang, rasio, naik, turun), fig


def prediksi_banyak(file, ambang):
    if file is None:
        raise gr.Error("Silakan upload file CSV terlebih dahulu.")
    path = file if isinstance(file, str) else file.name
    df = pd.read_csv(path)
    if "loan_percent_income" not in df.columns and {"loan_amnt", "person_income"} <= set(df.columns):
        df["loan_percent_income"] = (df["loan_amnt"] / df["person_income"]).round(2)
    kurang = [c for c in FITUR if c not in df.columns]
    if kurang:
        raise gr.Error(f"Kolom berikut tidak ada di CSV: {', '.join(kurang)}")

    hasil = df.copy()
    hasil.insert(0, "peluang_gagal_bayar", model.predict_proba(df[FITUR])[:, 1].round(3))
    hasil.insert(1, "keputusan", np.where(hasil["peluang_gagal_bayar"] >= ambang,
                                          "Tolak/Tinjau", "Setujui"))
    hasil = hasil.sort_values("peluang_gagal_bayar", ascending=False)
    out_path = "hasil_prediksi.csv"
    hasil.to_csv(out_path, index=False)

    n = len(hasil)
    tolak = hasil["keputusan"] == "Tolak/Tinjau"
    ringkas = f'''
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Pengajuan dinilai</div><div class="kpi-nilai">{n:,}</div></div>
      <div class="kpi"><div class="kpi-label">Disetujui</div><div class="kpi-nilai" style="color:{BIRU}">{(~tolak).sum():,}</div></div>
      <div class="kpi"><div class="kpi-label">Tolak / tinjau</div><div class="kpi-nilai" style="color:{ORANYE}">{tolak.sum():,}</div></div>
      <div class="kpi"><div class="kpi-label">Nilai pinjaman berisiko</div><div class="kpi-nilai">${hasil.loc[tolak, "loan_amnt"].sum():,.0f}</div></div>
    </div>'''

    fig = px.histogram(hasil, x="peluang_gagal_bayar", color="keputusan", nbins=20,
                       color_discrete_map={"Setujui": BIRU, "Tolak/Tinjau": ORANYE},
                       labels={"peluang_gagal_bayar": "Peluang gagal bayar", "keputusan": ""})
    fig.add_vline(x=ambang, line_dash="dash", line_color=NAVY,
                  annotation_text="ambang", annotation_position="top")
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Jumlah pengajuan")
    gaya(fig, "Sebaran skor risiko pengajuan", tinggi=320)
    return ringkas, fig, hasil, out_path


CSS = """
.gradio-container {max-width: 1280px !important; margin: auto; background: #F8FAFC;}
#hero {background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
       border-radius: 20px; padding: 30px 34px; color: white; margin-bottom: 6px;}
#hero h1 {color: white; font-size: 30px; margin: 0 0 6px 0; letter-spacing: -0.5px;}
#hero b {color: #FDBA74;}
#hero p {color: #CBD5E1; margin: 0; font-size: 15px; max-width: 760px;}
#hero .tag {display: inline-block; background: rgba(255,255,255,0.14); border-radius: 999px;
            padding: 4px 12px; font-size: 12px; margin: 0 6px 14px 0; color: #E0E7FF;}
.kpi-grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;}
.kpi {background: white; border: 1px solid #E2E8F0; border-radius: 16px; padding: 16px 18px;
      box-shadow: 0 1px 3px rgba(15,23,42,0.05);}
.kpi-label {color: #64748B; font-size: 13px; font-weight: 600;}
.kpi-nilai {color: #0F172A; font-size: 26px; font-weight: 800; margin-top: 4px;}
.kpi-ket {color: #94A3B8; font-size: 12px; margin-top: 2px;}
.panel {background: white !important; border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important; padding: 14px !important;}
.hasil-card {background: white; border: 1px solid #E2E8F0; border-radius: 16px; padding: 22px 24px;}
.hasil-status {font-weight: 800; font-size: 17px; text-transform: uppercase; letter-spacing: 0.5px;}
.hasil-angka {font-size: 54px; font-weight: 800; color: #0F172A; line-height: 1.1; margin-top: 6px;}
.hasil-sub {color: #64748B; font-size: 13px; margin: 4px 0;}
.hasil-saran {color: #334155; font-size: 14px; margin: 14px 0 6px 0;}
.gauge {position: relative; height: 12px; background: #E2E8F0; border-radius: 999px; margin: 14px 0 4px 0;}
.gauge-isi {height: 100%; border-radius: 999px;}
.gauge-ambang {position: absolute; top: -5px; width: 3px; height: 22px; background: #0F172A; border-radius: 2px;}
.faktor {margin-top: 12px;}
.faktor-judul {font-size: 12px; font-weight: 700; color: #64748B; text-transform: uppercase; margin-bottom: 6px;}
.chip {display: inline-block; padding: 5px 11px; border-radius: 999px; font-size: 13px;
       margin: 0 6px 6px 0; background: #F1F5F9; color: #334155;}
.chip-naik {background: #FFF1E8; color: #C2410C;}
.chip-turun {background: #EAF1FF; color: #1D4ED8;}
.kosong {background: white; border: 2px dashed #CBD5E1; border-radius: 16px; padding: 40px 24px;
         text-align: center; color: #64748B;}
footer {display: none !important;}
"""

TEMA = gr.themes.Soft(
    primary_hue="blue", neutral_hue="slate",
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "sans-serif"],
).set(button_primary_background_fill="#2563EB", button_primary_background_fill_hover="#1D4ED8",
      button_primary_text_color="white", block_radius="14px")


def kpi(label, nilai, ket="", warna="#0F172A"):
    return (f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-nilai" style="color:{warna}">{nilai}</div>'
            f'<div class="kpi-ket">{ket}</div></div>')


HERO = """
<div id="hero">
  <span class="tag">💳 Credit Scoring</span><span class="tag">Logistic Regression</span>
  <span class="tag">Kaggle · Credit Risk Dataset</span>
  <h1>Dashboard Prediksi Risiko Kredit</h1>
  <p>Menilai peluang calon peminjam <b>gagal bayar</b> sebelum pinjaman dicairkan.
     Jelajahi data, nilai satu pengajuan, atau proses banyak pengajuan sekaligus dari file CSV.</p>
</div>"""

KPI_ATAS = ('<div class="kpi-grid">'
            + kpi("Total data pinjaman", f"{len(data):,}", "setelah dibersihkan")
            + kpi("Tingkat gagal bayar", f"{data['loan_status'].mean():.1%}",
                  f"{data['loan_status'].sum():,} pinjaman", ORANYE)
            + kpi("Akurasi model", f"{AKURASI:.1%}", "pada 20% data uji", BIRU)
            + kpi("ROC-AUC", f"{AUC:.3f}", "1,0 = sempurna · 0,5 = acak", BIRU)
            + "</div>")

KOSONG = ('<div class="kosong"><div style="font-size:38px">🧾</div>'
          '<b>Belum ada penilaian</b><br>Isi data pengajuan di kiri, lalu klik '
          '<b>Nilai Pengajuan</b>.</div>')

with gr.Blocks(title="Dashboard Risiko Kredit") as demo:
    gr.HTML(HERO)
    gr.HTML(KPI_ATAS)

    # ---------- Tab 1 ----------
    with gr.Tab("📊 Eksplorasi Data"):
        with gr.Row(equal_height=True):
            with gr.Column(scale=2, elem_classes="panel"):
                gr.Plot(gambar_proporsi(), show_label=False)
            with gr.Column(scale=3, elem_classes="panel"):
                pilih_kat = gr.Dropdown([(NAMA_ID[c], c) for c in CAT], value="loan_grade",
                                        label="Bandingkan tingkat gagal bayar berdasarkan")
                plot_kat = gr.Plot(gambar_default_per("loan_grade"), show_label=False)
        with gr.Row(equal_height=True):
            with gr.Column(elem_classes="panel"):
                pilih_num = gr.Dropdown([(NAMA_ID[c], c) for c in NUM], value="loan_percent_income",
                                        label="Lihat sebaran fitur angka")
                plot_num = gr.Plot(gambar_distribusi("loan_percent_income"), show_label=False)
        with gr.Accordion("Lihat contoh data mentah", open=False):
            gr.Dataframe(data.head(15))
        pilih_kat.change(gambar_default_per, pilih_kat, plot_kat)
        pilih_num.change(gambar_distribusi, pilih_num, plot_num)

    # ---------- Tab 2 ----------
    with gr.Tab("🧮 Nilai Satu Pengajuan"):
        with gr.Row():
            with gr.Column(scale=5, elem_classes="panel"):
                gr.Markdown("#### 👤 Profil peminjam")
                with gr.Row():
                    age = gr.Slider(20, 80, value=28, step=1, label=NAMA_ID["person_age"])
                    emp_length = gr.Slider(0, 40, value=3, step=1, label=NAMA_ID["person_emp_length"])
                with gr.Row():
                    income = gr.Number(value=45000, precision=0, label=NAMA_ID["person_income"])
                    home = gr.Dropdown(PILIHAN["person_home_ownership"], value="RENT",
                                       label=NAMA_ID["person_home_ownership"])
                gr.Markdown("#### 💵 Detail pinjaman")
                with gr.Row():
                    amnt = gr.Number(value=10000, precision=0, label=NAMA_ID["loan_amnt"])
                    intent = gr.Dropdown(PILIHAN["loan_intent"], value="PERSONAL",
                                         label=NAMA_ID["loan_intent"])
                with gr.Row():
                    grade = gr.Radio(PILIHAN["loan_grade"], value="B",
                                     label="Grade pinjaman (A terbaik – G terburuk)")
                int_rate = gr.Slider(5, 24, value=11, step=0.1, label=NAMA_ID["loan_int_rate"])
                gr.Markdown("#### 🗂️ Riwayat kredit")
                with gr.Row():
                    hist_len = gr.Slider(2, 30, value=4, step=1,
                                         label=NAMA_ID["cb_person_cred_hist_length"])
                    default_file = gr.Radio(PILIHAN["cb_person_default_on_file"], value="N",
                                            label=NAMA_ID["cb_person_default_on_file"])
                with gr.Accordion("⚙️ Pengaturan ambang keputusan", open=False):
                    ambang = gr.Slider(0.1, 0.9, value=0.5, step=0.05,
                                       label="Ambang risiko (makin rendah = lembaga makin berhati-hati)")
                tombol = gr.Button("🔍 Nilai Pengajuan", variant="primary", size="lg")
            with gr.Column(scale=4):
                hasil_kartu = gr.HTML(KOSONG)
                with gr.Column(elem_classes="panel"):
                    hasil_plot = gr.Plot(show_label=False)

        input_satu = [ambang, age, income, emp_length, amnt, int_rate, hist_len,
                      home, intent, grade, default_file]
        tombol.click(prediksi_satu, inputs=input_satu, outputs=[hasil_kartu, hasil_plot])
        # Tombol contoh profil: klik untuk mengisi formulir, lalu tekan "Nilai Pengajuan"
        CONTOH = {
            "🟢 Profil aman": [35, 90000, 10, 8000, 7.5, 12, "MORTGAGE", "HOMEIMPROVEMENT", "A", "N"],
            "🟡 Profil menengah": [29, 52000, 4, 12000, 12.0, 6, "RENT", "DEBTCONSOLIDATION", "C", "N"],
            "🔴 Profil berisiko": [24, 28000, 1, 15000, 16.5, 3, "RENT", "MEDICAL", "D", "Y"],
        }
        gr.Markdown("**Coba contoh profil** (klik untuk mengisi formulir otomatis):")
        with gr.Row():
            for nama, nilai in CONTOH.items():
                gr.Button(nama, variant="secondary").click(
                    lambda *a, v=nilai: v, outputs=input_satu[1:]
                ).then(prediksi_satu, inputs=input_satu, outputs=[hasil_kartu, hasil_plot])

    # ---------- Tab 3 ----------
    with gr.Tab("📂 Nilai Banyak Pengajuan (CSV)"):
        with gr.Row():
            with gr.Column(scale=1, elem_classes="panel"):
                gr.Markdown("Upload CSV dengan kolom yang sama seperti dataset Kaggle "
                            "(kolom `loan_status` boleh ada, akan diabaikan).\n\n"
                            "Untuk mencoba, pakai **contoh_pengajuan.csv** yang dibuat otomatis "
                            "di panel Files Colab.")
                file_in = gr.File(label="Upload CSV", file_types=[".csv"])
                ambang_batch = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Ambang risiko")
                tombol_batch = gr.Button("🚀 Nilai semua pengajuan", variant="primary")
                file_out = gr.File(label="Unduh hasil")
            with gr.Column(scale=2):
                ringkasan = gr.HTML()
                with gr.Column(elem_classes="panel"):
                    plot_batch = gr.Plot(show_label=False)
        tabel_out = gr.Dataframe(label="Hasil penilaian (urut dari risiko tertinggi)")
        tombol_batch.click(prediksi_banyak, inputs=[file_in, ambang_batch],
                           outputs=[ringkasan, plot_batch, tabel_out, file_out])

    # ---------- Tab 4 ----------
    with gr.Tab("🎯 Kinerja Model"):
        gr.HTML('<div class="kpi-grid">'
                + kpi("Akurasi", f"{AKURASI:.1%}", "prediksi yang benar", BIRU)
                + kpi("Presisi (gagal bayar)", f"{PRESISI:.1%}", "yang ditandai berisiko & memang gagal bayar")
                + kpi("Recall (gagal bayar)", f"{RECALL:.1%}", "gagal bayar yang berhasil terdeteksi", ORANYE)
                + kpi("ROC-AUC", f"{AUC:.3f}", f"data uji {len(X_test):,} baris")
                + "</div>")
        with gr.Row(equal_height=True):
            with gr.Column(elem_classes="panel"):
                gr.Plot(gambar_confusion_matrix(), show_label=False)
            with gr.Column(elem_classes="panel"):
                gr.Plot(gambar_roc(), show_label=False)
        with gr.Row():
            with gr.Column(elem_classes="panel"):
                gr.Plot(gambar_koefisien(), show_label=False)
        with gr.Accordion("Classification report lengkap", open=False):
            gr.Code(LAPORAN, language=None, show_label=False)

if __name__ == "__main__":
    demo.launch(theme=TEMA, css=CSS)
