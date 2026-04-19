"""
Training complet du modèle Skill Match Predictor
À exécuter localement sur Mac (pas Colab)

Ce script :
1. Charge le CSV
2. Nettoie les données
3. Crée les labels
4. Encode les features
5. Entraîne le modèle PyTorch
6. Sauvegarde le modèle

Durée : ~5-10 minutes
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from collections import Counter
import time
import os

# ============================================================================
# Configuration
# ============================================================================
CSV_PATH = 'survey_results_public.csv'  # Mettre le CSV dans le même dossier
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.001

print("="*80)
print("🎯 SKILL MATCH PREDICTOR - TRAINING LOCAL")
print("="*80)

# Vérifier que le CSV existe
if not os.path.exists(CSV_PATH):
    print(f"\n❌ ERREUR : Fichier '{CSV_PATH}' introuvable")
    print("\n📌 Télécharge survey_results_public.csv et mets-le dans ce dossier")
    exit(1)

# ============================================================================
# PHASE 1 : Nettoyage
# ============================================================================
print("\n" + "="*80)
print("🧹 PHASE 1 : NETTOYAGE")
print("="*80)

print("\n📂 Chargement du CSV...")
df = pd.read_csv(CSV_PATH)
print(f"✅ {df.shape[0]:,} lignes × {df.shape[1]} colonnes")

# Colonnes
columns = [
    'YearsCode',
    'LanguageHaveWorkedWith',
    'DatabaseHaveWorkedWith',
    'PlatformHaveWorkedWith',
    'WebframeHaveWorkedWith',
]

df = df[columns].copy()

# Nettoyage
print("\n🔍 Filtrage...")
df = df[
    df['LanguageHaveWorkedWith'].notna() & 
    df['YearsCode'].notna()
].copy()

for col in ['DatabaseHaveWorkedWith', 'PlatformHaveWorkedWith', 'WebframeHaveWorkedWith']:
    df[col] = df[col].fillna('None')

df['YearsCode'] = pd.to_numeric(df['YearsCode'], errors='coerce')
df = df[df['YearsCode'].notna()]
df = df[df['YearsCode'] <= 50]

print(f"✅ Dataset nettoyé : {len(df):,} lignes")
print(f"📊 Expérience moyenne : {df['YearsCode'].mean():.1f} ans")

# ============================================================================
# PHASE 2 : Labels
# ============================================================================
print("\n" + "="*80)
print("🎯 PHASE 2 : LABELS")
print("="*80)

TASK = {
    'name': 'Développeur Web Full-Stack',
    'required_languages': ['JavaScript', 'HTML/CSS', 'SQL'],
    'preferred_languages': ['TypeScript', 'Python'],  # Bonus
    'required_frameworks': ['React', 'Node.js'],
    'preferred_tools': ['Docker', 'Git'],  # Bonus
    'min_years': 2,
    'preferred_years': 5  # Bonus si >= 5 ans
}

print(f"\n📌 Tâche : {TASK['name']}")

def can_do_task(row):
    """
    Fonction de scoring avec différents niveaux au lieu de 0/1 binaire.
    Retourne un score entre 0 et 1 basé sur plusieurs critères.
    """
    score = 0.0
    
    # Critère 1 : Expérience (max 0.3)
    years = row['YearsCode']
    if years < TASK['min_years']:
        return 0  # Disqualifié
    elif years >= TASK['preferred_years']:
        score += 0.3  # Bonus senior
    else:
        # Graduel entre min et preferred
        score += 0.15 + 0.15 * ((years - TASK['min_years']) / (TASK['preferred_years'] - TASK['min_years']))
    
    # Critère 2 : Langages requis (max 0.4)
    user_languages = set(str(row['LanguageHaveWorkedWith']).split(';'))
    required_langs = set(TASK['required_languages'])
    
    matched_required = len(required_langs & user_languages)
    if matched_required < len(required_langs):
        return 0  # Manque des langages critiques
    else:
        score += 0.3  # A tous les langages requis
        
        # Bonus pour langages préférés
        preferred_langs = set(TASK.get('preferred_languages', []))
        matched_preferred = len(preferred_langs & user_languages)
        score += 0.1 * (matched_preferred / max(len(preferred_langs), 1))
    
    # Critère 3 : Frameworks (max 0.2)
    user_frameworks = set(str(row['WebframeHaveWorkedWith']).split(';'))
    required_frameworks = set(TASK['required_frameworks'])
    
    matched_frameworks = len(required_frameworks & user_frameworks)
    if matched_frameworks == 0:
        return 0  # Aucun framework requis
    else:
        score += 0.2 * (matched_frameworks / len(required_frameworks))
    
    # Critère 4 : Outils bonus (max 0.1)
    user_platforms = set(str(row['PlatformHaveWorkedWith']).split(';'))
    preferred_tools = set(TASK.get('preferred_tools', []))
    
    if len(preferred_tools) > 0:
        matched_tools = len(preferred_tools & user_platforms)
        score += 0.1 * (matched_tools / len(preferred_tools))
    
    return min(score, 1.0)  # Cap à 1.0

print("\n🔄 Génération des labels...")
df['label'] = df.apply(can_do_task, axis=1)

count_1 = df['label'].sum()
pct_1 = (count_1 / len(df)) * 100

print(f"\n✅ Labels :")
print(f"   • Peut faire (1) : {count_1:,} ({pct_1:.1f}%)")
print(f"   • Ne peut pas (0) : {len(df) - count_1:,} ({100-pct_1:.1f}%)")

# ============================================================================
# PHASE 3 : Encodage
# ============================================================================
print("\n" + "="*80)
print("🔢 PHASE 3 : ENCODAGE")
print("="*80)

# Skills
all_skills_text = ';'.join(df['LanguageHaveWorkedWith'].astype(str)) + ';' + \
                  ';'.join(df['DatabaseHaveWorkedWith'].astype(str)) + ';' + \
                  ';'.join(df['PlatformHaveWorkedWith'].astype(str)) + ';' + \
                  ';'.join(df['WebframeHaveWorkedWith'].astype(str))

skill_counts = Counter(all_skills_text.split(';'))
min_count = int(len(df) * 0.01)
frequent_skills = [skill for skill, count in skill_counts.items() 
                   if count >= min_count and skill.strip() and skill.strip() != 'None']

print(f"\n📊 Skills fréquents : {len(frequent_skills)}")

def encode_skills(row):
    user_skills = set()
    for col in ['LanguageHaveWorkedWith', 'DatabaseHaveWorkedWith', 
                'PlatformHaveWorkedWith', 'WebframeHaveWorkedWith']:
        user_skills.update(str(row[col]).split(';'))
    return [1 if skill in user_skills else 0 for skill in frequent_skills]

print("\n🔄 Encodage...")
skills_matrix = np.array([encode_skills(row) for _, row in df.iterrows()])

scaler = StandardScaler()
years_scaled = scaler.fit_transform(df[['YearsCode']])

X = np.hstack([skills_matrix, years_scaled])
y = df['label'].values

print(f"✅ Features : {X.shape}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test).reshape(-1, 1)

print(f"✅ Train : {X_train.shape[0]:,} | Test : {X_test.shape[0]:,}")

# ============================================================================
# PHASE 4 : Modèle
# ============================================================================
print("\n" + "="*80)
print("🧠 PHASE 4 : MODÈLE PYTORCH")
print("="*80)

class SkillMatchNet(nn.Module):
    def __init__(self, input_size):
        super(SkillMatchNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)

input_size = X_train.shape[1]
model = SkillMatchNet(input_size)

print(f"\n✅ Architecture : {input_size} → 128 → 64 → 1")

criterion = nn.MSELoss()  # Mean Squared Error pour régression (0 à 1 continu)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# ============================================================================
# PHASE 5 : TRAINING
# ============================================================================
print("\n" + "="*80)
print("🚀 PHASE 5 : TRAINING")
print("="*80)
print(f"\n⚠️ Les epochs vont défiler (ça prend ~3-5 min)\n")

start_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    
    for batch_X, batch_y in train_loader:
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    avg_train_loss = epoch_loss / len(train_loader)
    
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        test_loss = criterion(test_outputs, y_test_tensor)
    
    if (epoch + 1) % 5 == 0:
        elapsed = time.time() - start_time
        print(f"Epoch [{epoch+1:3d}/{EPOCHS}] - Train: {avg_train_loss:.4f} - Test: {test_loss.item():.4f} - {elapsed:.1f}s")

total_time = time.time() - start_time
print(f"\n✅ Training terminé en {total_time:.1f}s")

# ============================================================================
# PHASE 6 : Évaluation
# ============================================================================
print("\n" + "="*80)
print("📊 PHASE 6 : ÉVALUATION")
print("="*80)

model.eval()
with torch.no_grad():
    y_pred_proba = model(X_test_tensor).numpy().flatten()
    # Pour les métriques, on considère >= 0.5 comme "peut faire"
    y_pred = (y_pred_proba >= 0.5).astype(int)
    y_test_binary = (y_test >= 0.5).astype(int)

acc = accuracy_score(y_test_binary, y_pred)
prec = precision_score(y_test_binary, y_pred, zero_division=0)
rec = recall_score(y_test_binary, y_pred, zero_division=0)
f1 = f1_score(y_test_binary, y_pred, zero_division=0)

print(f"\n✅ Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
print(f"✅ Precision : {prec:.4f}")
print(f"✅ Recall    : {rec:.4f}")
print(f"✅ F1-Score  : {f1:.4f}")

# Distribution des prédictions
print(f"\n📊 Distribution des prédictions :")
print(f"   • 0-20%  : {np.sum(y_pred_proba < 0.2)}")
print(f"   • 20-40% : {np.sum((y_pred_proba >= 0.2) & (y_pred_proba < 0.4))}")
print(f"   • 40-60% : {np.sum((y_pred_proba >= 0.4) & (y_pred_proba < 0.6))}")
print(f"   • 60-80% : {np.sum((y_pred_proba >= 0.6) & (y_pred_proba < 0.8))}")
print(f"   • 80-100%: {np.sum(y_pred_proba >= 0.8)}")

# ============================================================================
# PHASE 7 : Tests
# ============================================================================
print("\n" + "="*80)
print("🧪 PHASE 7 : TESTS")
print("="*80)

def test_profile(skills, years):
    user_skills_set = set(skills)
    skills_vector = [1 if skill in user_skills_set else 0 for skill in frequent_skills]
    years_norm = (years - scaler.mean_[0]) / scaler.scale_[0]
    features = torch.FloatTensor([skills_vector + [years_norm]])
    
    with torch.no_grad():
        prob = model(features).item()
    return prob

tests = [
    (['JavaScript', 'HTML/CSS'], 2, "Junior (manque SQL+React)"),
    (['JavaScript', 'HTML/CSS', 'SQL', 'React'], 3, "Intermédiaire (complet)"),
    (['JavaScript', 'TypeScript', 'HTML/CSS', 'SQL', 'React', 'Node.js'], 8, "Senior"),
    (['Python'], 1, "Débutant (mauvais skills)")
]

print("\n")
for skills, years, name in tests:
    prob = test_profile(skills, years)
    verdict = "✅" if prob >= 0.5 else "❌"
    print(f"{name:35s} : {prob:6.1%} {verdict}")

# ============================================================================
# PHASE 8 : Sauvegarde
# ============================================================================
print("\n" + "="*80)
print("💾 PHASE 8 : SAUVEGARDE")
print("="*80)

checkpoint = {
    'model_state_dict': model.state_dict(),
    'input_size': input_size,
    'task_name': 'Web_FullStack',
    'frequent_skills': frequent_skills,
    'scaler_mean': scaler.mean_[0],
    'scaler_scale': scaler.scale_[0],
}

torch.save(checkpoint, 'skill_match_model.pth', _use_new_zipfile_serialization=False)

print(f"\n✅ Modèle sauvegardé : skill_match_model.pth")
print(f"   • Accuracy : {acc:.2%}")
print(f"   • Skills : {len(frequent_skills)}")

print("\n" + "="*80)
print("✅ TERMINÉ !")
print("="*80)
print("\n📌 Lance maintenant : streamlit run app.py")
