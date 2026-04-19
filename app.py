"""
🎯 Skill Match Predictor
========================
Application Streamlit pour prédire si un développeur peut accomplir une tâche technique.

Projet : Advanced Practical Machine Learning
Étudiant : Ahmed Abidhiaf
Dataset : Stack Overflow Developer Survey
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from collections import Counter

# ============================================================================
# CONFIGURATION DE LA PAGE
# ============================================================================
st.set_page_config(
    page_title="Skill Match Predictor",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# STYLE CSS PERSONNALISÉ
# ============================================================================
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    .success-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    .warning-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DÉFINITION DU MODÈLE PYTORCH (même architecture que dans le notebook)
# ============================================================================
class SkillMatchNet(nn.Module):
    """
    Réseau de neurones pour prédire si un développeur peut accomplir une tâche.
    """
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

# ============================================================================
# DÉFINITION DES TÂCHES (même que dans le notebook)
# ============================================================================
TASKS = {
    'Web_FullStack': {
        'name': 'Développeur Web Full-Stack',
        'required_languages': ['JavaScript', 'HTML/CSS', 'SQL'],
        'required_frameworks': ['React', 'Node.js'],
        'min_years': 2,
        'description': 'Développer une application web complète (front + back)',
        'icon': '🌐'
    },
    'Data_Science': {
        'name': 'Data Scientist',
        'required_languages': ['Python', 'SQL'],
        'required_frameworks': [],
        'min_years': 2,
        'description': 'Analyser des données et créer des modèles ML',
        'icon': '📊'
    },
    'DevOps': {
        'name': 'DevOps Engineer',
        'required_languages': ['Bash/Shell (all shells)', 'Python'],
        'required_platforms': ['Docker', 'Kubernetes'],
        'min_years': 3,
        'description': 'Gérer l\'infrastructure et les déploiements',
        'icon': '⚙️'
    },
    'Backend_API': {
        'name': 'Développeur Backend',
        'required_languages': ['Python', 'SQL'],
        'required_databases': ['PostgreSQL', 'MySQL'],
        'min_years': 2,
        'description': 'Développer des APIs REST',
        'icon': '🔧'
    },
    'Frontend_Modern': {
        'name': 'Développeur Frontend Moderne',
        'required_languages': ['TypeScript', 'HTML/CSS', 'JavaScript'],
        'required_frameworks': ['React'],
        'min_years': 2,
        'description': 'Créer des interfaces utilisateur modernes',
        'icon': '🎨'
    },
    'Cloud_Developer': {
        'name': 'Cloud Developer',
        'required_languages': ['Python'],
        'required_platforms': ['Amazon Web Services (AWS)', 'Docker'],
        'min_years': 3,
        'description': 'Développer et déployer sur le cloud',
        'icon': '☁️'
    }
}

# Charger les skills depuis le modèle entraîné
@st.cache_data
def load_model_skills():
    """
    Charge la liste des skills depuis le modèle.
    CRITIQUE : Les skills doivent correspondre EXACTEMENT à celles du training.
    """
    try:
        checkpoint = torch.load('skill_match_model.pth', map_location=torch.device('cpu'), weights_only=False)
        skills = checkpoint.get('frequent_skills', [])
        if len(skills) == 0:
            st.error("⚠️ Le modèle ne contient pas de liste de skills")
            return []
        return skills
    except Exception as e:
        st.error(f"❌ Erreur de chargement des skills : {e}")
        return []

ALL_SKILLS = load_model_skills()

# ============================================================================
# FONCTION DE CHARGEMENT DU MODÈLE
# ============================================================================
@st.cache_resource
def load_model():
    """
    Charge le modèle PyTorch entraîné.
    """
    try:
        # PyTorch 2.6+ requires weights_only=False for models with custom objects
        checkpoint = torch.load('skill_match_model.pth', map_location=torch.device('cpu'), weights_only=False)
        
        model = SkillMatchNet(checkpoint['input_size'])
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, checkpoint
    except FileNotFoundError:
        st.error("⚠️ Modèle non trouvé ! Assurez-vous que 'skill_match_model.pth' est dans le même dossier.")
        st.stop()

# ============================================================================
# FONCTION DE PRÉDICTION
# ============================================================================
def predict_for_developer(selected_skills, years_code, model, checkpoint):
    """
    Prédit la probabilité qu'un développeur puisse accomplir chaque tâche.
    """
    frequent_skills = checkpoint['frequent_skills']
    scaler_mean = checkpoint['scaler_mean']
    scaler_scale = checkpoint['scaler_scale']
    
    # Encoder les skills
    user_skills_set = set(selected_skills)
    skills_vector = [1 if skill in user_skills_set else 0 for skill in frequent_skills]
    
    # Normaliser l'expérience
    years_normalized = (years_code - scaler_mean) / scaler_scale
    
    # Combiner les features
    features = np.array(skills_vector + [years_normalized]).reshape(1, -1)
    features_tensor = torch.FloatTensor(features)
    
    # Prédiction
    with torch.no_grad():
        probability = model(features_tensor).item()
    
    return probability

# ============================================================================
# FONCTION POUR VÉRIFIER LES SKILLS MANQUANTES
# ============================================================================
def get_missing_skills(selected_skills, task_requirements):
    """
    Identifie les compétences manquantes pour une tâche.
    """
    missing = []
    
    # Vérifier les langages
    required_langs = set(task_requirements.get('required_languages', []))
    user_langs = set(selected_skills)
    missing_langs = required_langs - user_langs
    missing.extend(list(missing_langs))
    
    # Vérifier les frameworks
    if 'required_frameworks' in task_requirements and task_requirements['required_frameworks']:
        required_frameworks = set(task_requirements['required_frameworks'])
        has_framework = any(fw in selected_skills for fw in required_frameworks)
        if not has_framework:
            missing.append(f"Au moins 1 parmi : {', '.join(required_frameworks)}")
    
    # Vérifier les platforms
    if 'required_platforms' in task_requirements and task_requirements['required_platforms']:
        required_platforms = set(task_requirements['required_platforms'])
        has_platform = any(plat in selected_skills for plat in required_platforms)
        if not has_platform:
            missing.append(f"Au moins 1 parmi : {', '.join(required_platforms)}")
    
    # Vérifier les databases
    if 'required_databases' in task_requirements and task_requirements['required_databases']:
        required_dbs = set(task_requirements['required_databases'])
        has_db = any(db in selected_skills for db in required_dbs)
        if not has_db:
            missing.append(f"Au moins 1 parmi : {', '.join(required_dbs)}")
    
    return missing

# ============================================================================
# INTERFACE PRINCIPALE
# ============================================================================
def main():
    # Header
    st.markdown('<h1 class="main-header">🎯 Skill Match Predictor</h1>', unsafe_allow_html=True)
    st.markdown("""
    <p style='text-align: center; font-size: 1.2rem; color: #666;'>
    Prédisez si un développeur peut accomplir une tâche technique donnée
    </p>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charger le modèle
    model, checkpoint = load_model()
    
    # Sidebar : Inputs
    with st.sidebar:
        st.header("👤 Profil du Développeur")
        
        # Expérience
        years_code = st.slider(
            "📅 Années d'expérience en programmation",
            min_value=1,
            max_value=50,
            value=5,
            help="Nombre total d'années d'expérience en développement"
        )
        
        st.markdown("---")
        
        # Sélection des skills
        st.subheader("💼 Compétences")
        
        # Sélection des skills (toutes celles du modèle)
        selected_skills = st.multiselect(
            "🔍 Recherchez et sélectionnez vos compétences",
            ALL_SKILLS,
            default=[],
            help="Tapez pour rechercher (ex: 'Java', 'React', 'Docker')",
            key="skills_selector"
        )
        
        if len(selected_skills) > 0:
            st.success(f"✅ **{len(selected_skills)} compétences** sélectionnées")
            with st.expander("📋 Voir les compétences sélectionnées"):
                for i, skill in enumerate(selected_skills, 1):
                    st.write(f"{i}. {skill}")
        else:
            st.warning("⚠️ Aucune compétence sélectionnée")
        
        st.markdown("---")
        st.info(f"✅ **{len(selected_skills)} compétences sélectionnées**")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📋 Résumé du Profil")
        
        st.markdown(f"""
        <div class="metric-card">
            <h3>👤 Profil</h3>
            <p><strong>Expérience :</strong> {years_code} ans</p>
            <p><strong>Compétences :</strong> {len(selected_skills)}</p>
        </div>
        """, unsafe_allow_html=True)
        
        with st.expander("🔍 Voir toutes les compétences sélectionnées"):
            if selected_skills:
                for i, skill in enumerate(selected_skills, 1):
                    st.write(f"{i}. {skill}")
            else:
                st.warning("Aucune compétence sélectionnée")
    
    with col2:
        st.header("🎯 Tâche à Évaluer")
        
        # Sélection de la tâche
        task_options = {task_id: f"{info['icon']} {info['name']}" for task_id, info in TASKS.items()}
        selected_task_id = st.selectbox(
            "Choisissez la tâche",
            options=list(task_options.keys()),
            format_func=lambda x: task_options[x]
        )
        
        task_info = TASKS[selected_task_id]
        
        st.markdown(f"""
        <div class="metric-card">
            <h3>{task_info['icon']} {task_info['name']}</h3>
            <p>{task_info['description']}</p>
            <p><strong>Expérience minimum :</strong> {task_info['min_years']} ans</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Bouton de prédiction
    if st.button("🚀 Prédire la Capacité", type="primary", use_container_width=True):
        if not selected_skills:
            st.error("⚠️ Veuillez sélectionner au moins une compétence !")
        else:
            with st.spinner("🔮 Analyse en cours..."):
                # Prédiction
                probability = predict_for_developer(selected_skills, years_code, model, checkpoint)
                
                # Affichage du résultat
                st.markdown("## 📊 Résultat de la Prédiction")
                
                # Jauge de probabilité
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=probability * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Probabilité de Réussite", 'font': {'size': 24}},
                    delta={'reference': 50, 'increasing': {'color': "green"}},
                    gauge={
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "darkblue"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 30], 'color': '#ffcccc'},
                            {'range': [30, 70], 'color': '#ffffcc'},
                            {'range': [70, 100], 'color': '#ccffcc'}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Verdict
                col1, col2, col3 = st.columns([1, 2, 1])
                
                with col2:
                    if probability >= 0.5:
                        st.markdown(f"""
                        <div class="success-box">
                            <h2>✅ PEUT FAIRE LA TÂCHE</h2>
                            <p style='font-size: 1.5rem;'>Probabilité : {probability:.1%}</p>
                            <p>Ce développeur a les compétences nécessaires pour accomplir cette tâche.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="warning-box">
                            <h2>❌ NE PEUT PAS FAIRE LA TÂCHE</h2>
                            <p style='font-size: 1.5rem;'>Probabilité : {probability:.1%}</p>
                            <p>Ce développeur manque de compétences pour cette tâche.</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Compétences manquantes
                missing_skills = get_missing_skills(selected_skills, task_info)
                
                if missing_skills:
                    st.markdown("### 📝 Compétences Manquantes")
                    st.warning(f"Pour améliorer vos chances, il faudrait acquérir :")
                    for skill in missing_skills:
                        st.write(f"- {skill}")
                
                # Vérification de l'expérience
                if years_code < task_info['min_years']:
                    st.markdown("### ⏰ Expérience Insuffisante")
                    st.error(f"Expérience requise : {task_info['min_years']} ans (vous avez {years_code} ans)")
                
                st.markdown("---")
                
                # Prédictions pour toutes les tâches
                st.markdown("### 📊 Probabilités pour Toutes les Tâches")
                
                all_predictions = {}
                for task_id, task in TASKS.items():
                    prob = predict_for_developer(selected_skills, years_code, model, checkpoint)
                    all_predictions[task['name']] = prob * 100
                
                # Graphique en barres
                df_pred = pd.DataFrame({
                    'Tâche': list(all_predictions.keys()),
                    'Probabilité (%)': list(all_predictions.values())
                })
                
                fig = px.bar(
                    df_pred,
                    x='Probabilité (%)',
                    y='Tâche',
                    orientation='h',
                    color='Probabilité (%)',
                    color_continuous_scale='RdYlGn',
                    range_color=[0, 100]
                )
                
                fig.update_layout(
                    height=400,
                    xaxis_title="Probabilité de Réussite (%)",
                    yaxis_title="",
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# FOOTER
# ============================================================================
    st.markdown("---")
    st.markdown("""
    <p style='text-align: center; color: #666;'>
    🎓 <strong>Projet :</strong> Advanced Practical Machine Learning<br>
    👨‍💻 <strong>Étudiant :</strong> Ahmed Abidhiaf | <strong>École :</strong> Aivancity Paris<br>
    📊 <strong>Dataset :</strong> Stack Overflow Developer Survey (31,147 développeurs)
    </p>
    """, unsafe_allow_html=True)

# ============================================================================
# POINT D'ENTRÉE
# ============================================================================
if __name__ == "__main__":
    main()
