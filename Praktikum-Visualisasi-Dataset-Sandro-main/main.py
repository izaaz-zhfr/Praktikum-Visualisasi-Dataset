import os
os.makedirs('images', exist_ok=True)  # ← PINDAH KE SINI, paling atas

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import datetime as dt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from scipy import stats

# LANGKAH 1: LOAD DATA
df = pd.read_csv('data_praktikum_analisis_data.csv')
print(df.head())

# LANGKAH 2: INSPEKSI & PEMBERSIHAN DATA
df.info()
df.isnull().sum()
df = df[df['Price_Per_Unit'] > 0]
df = df.dropna(subset=['Total_Sales'])
df['Order_Date'] = pd.to_datetime(df['Order_Date'])

# LANGKAH 3: ANALISIS & VISUALISASI
# --- Tren Penjualan Bulanan ---
df['Month'] = df['Order_Date'].dt.to_period('M').astype(str)
monthly_sales = df.groupby('Month')['Total_Sales'].sum()

plt.figure(figsize=(10, 5))
plt.plot(monthly_sales.index, monthly_sales.values, marker='o', color='b')
plt.xticks(rotation=45)
plt.title('Tren Penjualan Bulanan')
plt.tight_layout()
plt.savefig('images/tren_bulanan.png', dpi=150, bbox_inches='tight')  # ← nama unik
plt.show()

# Heatmap Korelasi
correlation = df[['Total_Sales', 'Ad_Budget', 'Price_Per_Unit']].corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title('Peta Korelasi Antar Variabel')
plt.savefig('images/heatmap_korelasi.png', dpi=150, bbox_inches='tight')  # ← nama unik
plt.show()

# TUGAS 1
np.random.seed(42)
dummy_produk = pd.DataFrame({
    'Product_Category': ['Electronics', 'Fashion', 'Books', 'Home Decor', 'Sports',
                         'Toys', 'Beauty', 'Grocery', 'Automotive', 'Music'],
    'Inventory': [500, 120, 80, 300, 450, 60, 200, 350, 410, 90],
    'Quantity_Sold': [30, 95, 70, 40, 25, 88, 110, 300, 20, 75]
})

plt.figure(figsize=(8, 5))
plt.scatter(dummy_produk['Inventory'], dummy_produk['Quantity_Sold'], color='steelblue', s=100)
for i, row in dummy_produk.iterrows():
    plt.annotate(row['Product_Category'], (row['Inventory'], row['Quantity_Sold']),
                 textcoords="offset points", xytext=(5, 5), fontsize=8)
plt.axvline(x=250, color='red', linestyle='--', label='Batas Stok Tinggi')
plt.axhline(y=50, color='orange', linestyle='--', label='Batas Penjualan Rendah')
plt.xlabel('Stok (Inventory)')
plt.ylabel('Jumlah Terjual')
plt.title('Identifikasi Produk: Stok Tinggi vs Penjualan Rendah\n(Data Dummy)')
plt.legend()
plt.tight_layout()
plt.savefig('images/scatter_stok_penjualan.png', dpi=150, bbox_inches='tight')  # ← nama unik
plt.show()

produk_masalah = dummy_produk[(dummy_produk['Inventory'] > 250) &
                               (dummy_produk['Quantity_Sold'] < 50)]
print("\nProduk dengan stok tinggi tapi penjualan rendah:")
print(produk_masalah)

# TUGAS 2: RFM
snapshot_date = df['Order_Date'].max() + dt.timedelta(days=1)
rfm = df.groupby('CustomerID').agg({
    'Order_Date': lambda x: (snapshot_date - x.max()).days,
    'Order_ID': 'count',
    'Total_Sales': 'sum'
})
rfm.columns = ['Recency', 'Frequency', 'Monetary']
rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5, 4, 3, 2, 1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])
rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1, 2, 3, 4, 5])
rfm['RFM_Group'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)
print("\nRFM Analysis:")
print(rfm.head())

# TUGAS 3: Geografis
dummy_geo = pd.DataFrame({
    'Region': ['Jawa Timur', 'Jawa Barat', 'Jakarta', 'Sumatera',
               'Kalimantan', 'Sulawesi', 'Bali', 'Papua'],
    'Profit_Margin': [12.5, 18.3, 22.1, 9.8, 7.2, 14.6, 20.4, 5.1]
})
dummy_geo_sorted = dummy_geo.sort_values('Profit_Margin')

plt.figure(figsize=(8, 5))
plt.barh(dummy_geo_sorted['Region'], dummy_geo_sorted['Profit_Margin'],
         color=['tomato' if x < 10 else 'steelblue' for x in dummy_geo_sorted['Profit_Margin']])
plt.xlabel('Profit Margin (%)')
plt.title('Profit Margin per Wilayah (Terendah ke Tertinggi)\n(Data Dummy)')
plt.tight_layout()
plt.savefig('images/profit_margin_wilayah.png', dpi=150, bbox_inches='tight')  # ← nama unik
plt.show()

print("\nWilayah dengan Profit Margin terendah:")
print(dummy_geo_sorted.head(3))

# TUGAS 4: Diskon
np.random.seed(0)
n = 150
dummy_diskon = pd.DataFrame({
    'Discount_Percentage': np.random.uniform(0, 50, n),
    'Total_Sales': np.random.uniform(500000, 10000000, n),
    'New_Customer': np.random.randint(0, 2, n)
})
grup_tinggi = dummy_diskon[dummy_diskon['Discount_Percentage'] > 20]
grup_rendah = dummy_diskon[dummy_diskon['Discount_Percentage'] <= 20]

print(f"\nRata-rata penjualan diskon >20%  : Rp {grup_tinggi['Total_Sales'].mean():,.0f}")
print(f"Rata-rata penjualan diskon <=20% : Rp {grup_rendah['Total_Sales'].mean():,.0f}")

plt.figure(figsize=(6, 4))
plt.bar(['Diskon > 20%', 'Diskon ≤ 20%'],
        [grup_tinggi['Total_Sales'].mean(), grup_rendah['Total_Sales'].mean()],
        color=['tomato', 'steelblue'])
plt.title('Pengaruh Diskon terhadap Rata-rata Total Penjualan\n(Data Dummy)')
plt.ylabel('Rata-rata Total Sales (Rp)')
plt.tight_layout()
plt.savefig('images/pengaruh_diskon.png', dpi=150, bbox_inches='tight')  # ← nama unik
plt.show()

t_stat, p_value = stats.ttest_ind(grup_tinggi['Total_Sales'], grup_rendah['Total_Sales'])
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value    : {p_value:.4f}")
if p_value < 0.05:
    print("SIGNIFIKAN — Diskon >20% terbukti meningkatkan penjualan")
else:
    print("TIDAK signifikan — Diskon >20% tidak terbukti meningkatkan penjualan")

# LANGKAH 4: REGRESI LINEAR
category_sales = df.groupby('Product_Category')['Total_Sales'].sum().sort_values()
category_sales.plot(kind='barh')
plt.title('Penjualan Berdasarkan Kategori Produk')
plt.xlabel('Total Sales')
plt.tight_layout()
plt.savefig('images/penjualan_kategori.png', dpi=150, bbox_inches='tight')  # ← nama unik
plt.show()

X = df[['Ad_Budget']]
y = df['Total_Sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
print(f"\nKoefisien Iklan  : {model.coef_[0]:,.2f}")
print(f"Akurasi (R2 Score): {model.score(X_test, y_test):.4f}")