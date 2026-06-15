import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB


chemin = r"C:\Users\USER\Desktop\Master 1 data science\SEMESTRE 2\Visualisation des données\10 DATASETS DESEQUILIBRES"

fichiers = [
    "abalone9-18.csv",
    "ecoli-0-1-4-7_vs_5-6.csv",
    "ecoli4.csv",
    "glass-0-1-6_vs_2.csv",
    "glass-0-1-6_vs_5.csv",
    "glass2.csv",
    "glass4.csv",
    "page-blocks-1-3_vs_4.csv",
    "shuttle-c0-vs-c4.csv",
    "yeast-1_vs_7.csv",
]


def nettoyer(df):
    # Certains fichiers ont un nom de classe un peu bizarre comme "Class {".
    # Pour simplifier, je renomme toujours la derniere colonne en "Class".
    df = df.copy()
    df.columns = [str(c).strip().replace("{", "").replace("'", "") for c in df.columns]
    df = df.rename(columns={df.columns[-1]: "Class"})
    df["Class"] = df["Class"].astype(str).str.strip().str.replace("'", "")
    return df


# Question 1 : charger les 10 datasets et visualiser les classes.
for nom in fichiers:
    df = pd.read_csv(os.path.join(chemin, nom))
    df = nettoyer(df)

    print("\nDataset :", nom)
    print(df["Class"].value_counts())

    df["Class"].value_counts().plot(kind="bar")
    plt.title("Repartition des classes - " + nom)
    plt.xlabel("Classe")
    plt.ylabel("Nombre")
    plt.tight_layout()
    plt.show()


# Question 3 : exemple de visualisation apres equilibrage.
df = pd.read_csv(os.path.join(chemin, "abalone9-18_equilibre.csv"))
df = nettoyer(df)
print("\nDataset equilibre : abalone9-18_equilibre.csv")
print(df["Class"].value_counts())

df["Class"].value_counts().plot(kind="bar")
plt.title("Classes apres equilibrage")
plt.xlabel("Classe")
plt.ylabel("Nombre")
plt.tight_layout()
plt.show()


# Question 4 : cinq types de visualisation sur un dataset.
df = pd.read_csv(os.path.join(chemin, "glass2.csv"))
df = nettoyer(df)
colonnes_num = df.select_dtypes(include="number").columns

df["Class"].value_counts().plot(kind="bar")
plt.title("Diagramme en barres")
plt.show()

df[colonnes_num[0]].plot(kind="hist")
plt.title("Histogramme")
plt.show()

plt.scatter(df[colonnes_num[0]], df[colonnes_num[1]])
plt.xlabel(colonnes_num[0])
plt.ylabel(colonnes_num[1])
plt.title("Nuage de points")
plt.show()

sns.boxplot(x=df["Class"], y=df[colonnes_num[0]])
plt.title("Boite a moustaches")
plt.show()

sns.heatmap(df[colonnes_num].corr())
plt.title("Heatmap de correlation")
plt.show()


# Question 5 : meme graphe avec plusieurs librairies.
df = pd.read_csv(os.path.join(chemin, "abalone9-18.csv"))
df = nettoyer(df)
table = df["Class"].value_counts()

plt.bar(table.index, table.values)
plt.title("Matplotlib")
plt.show()

table.plot(kind="bar")
plt.title("Pandas")
plt.show()

sns.countplot(x=df["Class"])
plt.title("Seaborn")
plt.show()


# Questions 6, 7 et 8 : modeles, F1, accuracy et matrice de confusion.
df = pd.read_csv(os.path.join(chemin, "abalone9-18.csv"))
df = nettoyer(df)

X = df.drop(columns=["Class"])
y = df["Class"]
y = LabelEncoder().fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

modeles = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
}

f1_resultats = {}
accuracy_resultats = []

for nom, modele in modeles.items():
    modele.fit(X_train, y_train)
    prediction = modele.predict(X_test)

    f1 = f1_score(y_test, prediction)
    f1_resultats[nom] = f1

    scores = cross_val_score(modele, X, y, cv=5, scoring="accuracy")
    for s in scores:
        accuracy_resultats.append({"algorithme": nom, "accuracy": s})

pd.Series(f1_resultats).plot(kind="bar")
plt.title("F1-Measure")
plt.ylabel("Score")
plt.tight_layout()
plt.show()

accuracy_df = pd.DataFrame(accuracy_resultats)
sns.boxplot(data=accuracy_df, x="algorithme", y="accuracy")
plt.xticks(rotation=30)
plt.title("Accuracy")
plt.tight_layout()
plt.show()

modele = RandomForestClassifier()
modele.fit(X_train, y_train)
prediction = modele.predict(X_test)
cm = confusion_matrix(y_test, prediction)
ConfusionMatrixDisplay(cm).plot()
plt.title("Matrice de confusion")
plt.show()


# Question 9 : nuage de points.
df = pd.read_csv(os.path.join(chemin, "glass2.csv"))
df = nettoyer(df)
colonnes_num = df.select_dtypes(include="number").columns

plt.scatter(df[colonnes_num[0]], df[colonnes_num[1]])
plt.title("Nuage de points")
plt.xlabel(colonnes_num[0])
plt.ylabel(colonnes_num[1])
plt.show()


# Question 10 : graphe de courbe.
df = pd.read_csv(os.path.join(chemin, "shuttle-c0-vs-c4.csv"))
df = nettoyer(df)
colonnes_num = df.select_dtypes(include="number").columns

plt.plot(df[colonnes_num[0]].head(100))
plt.title("Graphe de courbe")
plt.xlabel("Observation")
plt.ylabel(colonnes_num[0])
plt.show()


# Questions 11, 12 et 13 : graphes interactifs avec Plotly.
import plotly.express as px

df = pd.read_csv(os.path.join(chemin, "glass2.csv"))
df = nettoyer(df)
colonnes_num = df.select_dtypes(include="number").columns

fig = px.scatter(df, x=colonnes_num[0], y=colonnes_num[1], title="Graphe interactif")
fig.show()

fig = px.scatter(df, x=colonnes_num[0], y=colonnes_num[1], title="Graphe avec zoom")
fig.update_layout(dragmode="zoom")
fig.show()

fig = px.scatter(
    df,
    x=colonnes_num[0],
    y=colonnes_num[1],
    hover_data=df.columns,
    title="Graphe avec infobulle",
)
fig.show()


# Question 14 : carte satellite avec Folium.
# Si Folium n'est pas installe, il faut faire : pip install folium
try:
    import folium

    carte = folium.Map(location=[14.7167, -17.4677], zoom_start=12)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite",
    ).add_to(carte)
    carte.save("carte_satellite.html")
except ImportError:
    print("Folium n'est pas installe. Installer avec : pip install folium")


# Question 15 : diagramme circulaire.
df = pd.read_csv(os.path.join(chemin, "abalone9-18.csv"))
df = nettoyer(df)

df["Class"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Diagramme circulaire")
plt.ylabel("")
plt.show()
