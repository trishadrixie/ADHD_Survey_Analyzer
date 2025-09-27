import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import os

# 📂 1. Load your data
df = pd.read_csv('pediatric_adhd_survey_binary_gender.csv')

# 🧼 2. Clean data
df = df.dropna()
df['Gender'] = df['Gender'].str.strip().str.upper()

# 🧠 3. Score calculation
inattentive_qs = ['Q1','Q2','Q3','Q9','Q10','Q11']
hyperactive_qs = ['Q4','Q5','Q6','Q7','Q8','Q12']

df['InattentiveScore'] = df[inattentive_qs].sum(axis=1)
df['HyperactiveScore'] = df[hyperactive_qs].sum(axis=1)
df['CombinedScore'] = df['InattentiveScore'] + df['HyperactiveScore']

# 🚩 5. Flag likely ADHD
df['LikelyADHD'] = (df['CombinedScore'] >= 24).astype(int)

# 📊 4. Visualization functions
def plot_hist(score_col, title, filename):
    plt.figure(figsize=(8,5))
    sns.histplot(df[score_col], kde=True, bins=range(df[score_col].min(), df[score_col].max()+2), color='skyblue')
    plt.title(title)
    plt.xlabel(score_col)
    plt.ylabel("Count")
    save_path = f'outputs/figures/{filename}'
    plt.savefig(save_path)
    return plt.gcf()

def plot_box_by_age():
    # Adjust bins to cover 6–17
    df['AgeGroup'] = pd.cut(df['Age'], bins=[5,7,9,11,13,15,17,18],
                             labels=["6-7","8-9","10-11","12-13","14-15","16-17","17+"])
    plt.figure(figsize=(10,6))
    sns.boxplot(x='AgeGroup', y='CombinedScore', data=df, palette="pastel")
    plt.title("Combined ADHD Score by Age Group")
    plt.xlabel("Age Group")
    plt.ylabel("Combined ADHD Score")
    save_path = 'outputs/figures/score_by_age.png'
    plt.savefig(save_path)
    return plt.gcf()

def plot_corr_heatmap():
    plt.figure(figsize=(12,10))
    corr = df[inattentive_qs + hyperactive_qs].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Symptom Question Correlation")
    save_path = 'outputs/figures/heatmap.png'
    plt.savefig(save_path)
    return plt.gcf()

# 📁 Ensure output folder exists
os.makedirs('outputs/figures', exist_ok=True)

# 📄 Export PDF
pdf_path = 'outputs/ADHD_Report.pdf'
with PdfPages(pdf_path) as pdf:
    pdf.savefig(plot_hist('InattentiveScore', 'Inattentive Score Distribution', 'inattentive_dist.png'))
    plt.close()
    
    pdf.savefig(plot_hist('HyperactiveScore', 'Hyperactive Score Distribution', 'hyperactive_dist.png'))
    plt.close()
    
    pdf.savefig(plot_hist('CombinedScore', 'Combined ADHD Score Distribution', 'combined_dist.png'))
    plt.close()
    
    pdf.savefig(plot_box_by_age())
    plt.close()
    
    pdf.savefig(plot_corr_heatmap())
    plt.close()

print("✅ Done! Check your outputs:")
print("📊 Graphs: outputs/figures/")
print("📄 PDF Report: outputs/ADHD_Report.pdf")
