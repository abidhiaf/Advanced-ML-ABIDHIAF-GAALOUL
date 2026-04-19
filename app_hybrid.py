"""
Skill Match Predictor - Version Hybride
Interface complète avec gestion des tâches personnalisées
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from task_manager import TaskManager
import plotly.graph_objects as go
import plotly.express as px

# Configuration de la page
st.set_page_config(
    page_title="Skill Match Predictor",
    page_icon="🎯",
    layout="wide"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .success-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
    }
    .danger-box {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Architecture du modèle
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

# Charger le modèle ML
@st.cache_resource
def load_ml_model():
    """Charge le modèle PyTorch"""
    try:
        checkpoint = torch.load('skill_match_model.pth', map_location=torch.device('cpu'), weights_only=False)
        
        model = SkillMatchNet(checkpoint['input_size'])
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, checkpoint
    except Exception as e:
        st.error(f"Erreur de chargement du modèle ML : {e}")
        return None, None

# Initialiser le Task Manager
@st.cache_resource
def load_task_manager():
    """Charge le gestionnaire de tâches"""
    return TaskManager()

# Fonction de prédiction hybride
def predict_hybrid(user_skills, years_experience, task_id, use_ml=True):
    """
    Prédiction hybride : Règles + ML
    """
    tm = load_task_manager()
    
    # 1. Calcul basé sur les règles
    rule_result = tm.calculate_score(user_skills, years_experience, task_id)
    
    if rule_result['score'] == 0:
        # Disqualifié par les règles
        return rule_result
    
    # 2. Si qualifié, utiliser aussi le modèle ML
    if use_ml:
        model, checkpoint = load_ml_model()
        
        if model is not None:
            # Encoder pour le modèle ML
            frequent_skills = checkpoint['frequent_skills']
            scaler_mean = checkpoint['scaler_mean']
            scaler_scale = checkpoint['scaler_scale']
            
            user_skills_set = set(user_skills)
            skills_vector = [1 if skill in user_skills_set else 0 for skill in frequent_skills]
            years_norm = (years_experience - scaler_mean) / scaler_scale
            
            features = torch.FloatTensor([skills_vector + [years_norm]])
            
            with torch.no_grad():
                ml_score = model(features).item()
            
            # Combiner intelligemment : prendre le MAX entre règles et hybride
            # Cela évite que le ML tire le score vers le bas
            hybrid_score = 0.6 * rule_result['score'] + 0.4 * ml_score
            final_score = max(rule_result['score'], hybrid_score)
            
            rule_result['score'] = final_score
            rule_result['breakdown']['ml_score'] = ml_score
            rule_result['breakdown']['hybrid_score'] = hybrid_score
            rule_result['breakdown']['final_strategy'] = 'rules' if final_score == rule_result['score'] else 'hybrid'
    
    return rule_result

# ============================================================================
# INTERFACE PRINCIPALE
# ============================================================================

# Header
st.markdown('<h1 class="main-header">🎯 Skill Match Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Système hybride de matching intelligent (ML + Règles)</p>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs(["📊 Évaluation", "🎯 Gérer les Tâches", "📈 Statistiques"])

# ============================================================================
# TAB 1 : ÉVALUATION
# ============================================================================
with tab1:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("👤 Profil du Candidat")
        
        # Chargement des skills
        model, checkpoint = load_ml_model()
        all_skills = checkpoint['frequent_skills'] if checkpoint else []
        
        selected_skills = st.multiselect(
            "🔍 Compétences",
            all_skills,
            help="Tapez pour rechercher",
            key="eval_skills"
        )
        
        years_exp = st.slider(
            "📅 Années d'expérience",
            min_value=0,
            max_value=30,
            value=5,
            key="eval_years"
        )
        
        if selected_skills:
            st.success(f"✅ {len(selected_skills)} compétences sélectionnées")
        
        st.markdown("---")
        
        # Sélection de la tâche
        st.subheader("🎯 Tâche à Évaluer")
        
        tm = load_task_manager()
        tasks = tm.get_all_tasks()
        
        task_options = {task['name']: task['id'] for task in tasks}
        
        selected_task_name = st.selectbox(
            "Choisissez une tâche",
            options=list(task_options.keys()),
            key="eval_task"
        )
        
        selected_task_id = task_options[selected_task_name]
        task = tm.get_task(selected_task_id)
        
        if task:
            st.info(f"📝 {task['description']}")
            
            with st.expander("🔍 Voir les requirements"):
                st.write("**Requis:**", ", ".join(task['required_skills']))
                if task['required_frameworks']:
                    st.write("**Frameworks:**", ", ".join(task['required_frameworks']))
                if task['preferred_skills']:
                    st.write("**Bonus:**", ", ".join(task['preferred_skills']))
                st.write(f"**Expérience min:** {task['min_years']} ans")
        
        st.markdown("---")
        
        use_ml = st.checkbox("🧠 Utiliser le modèle ML (hybride)", value=True)
        
        predict_button = st.button("🚀 Prédire la Capacité", type="primary", width='stretch')
    
    with col2:
        st.subheader("📊 Résultat de l'Évaluation")
        
        if predict_button and selected_skills:
            with st.spinner("Calcul en cours..."):
                result = predict_hybrid(selected_skills, years_exp, selected_task_id, use_ml)
                
                # Affichage du score
                score_pct = result['score'] * 100
                
                if score_pct == 0:
                    st.markdown(f"""
                    <div class="danger-box">
                        <h2>❌ NE PEUT PAS FAIRE LA TÂCHE</h2>
                        <h1>{score_pct:.1f}%</h1>
                        <p>{result['breakdown'].get('disqualified', 'Profil non qualifié')}</p>
                    </div>
                    """, unsafe_allow_html=True)
                elif score_pct >= 70:
                    st.markdown(f"""
                    <div class="success-box">
                        <h2>✅ PEUT FAIRE LA TÂCHE</h2>
                        <h1>{score_pct:.1f}%</h1>
                        <p>Ce candidat correspond bien au profil recherché</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                                padding: 1.5rem; border-radius: 10px; color: white;">
                        <h2>⚠️ PEUT PROBABLEMENT FAIRE LA TÂCHE</h2>
                        <h1>{score_pct:.1f}%</h1>
                        <p>Profil acceptable mais avec des lacunes</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Jauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=score_pct,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Probabilité de Réussite"},
                    delta={'reference': 70},
                    gauge={
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 30], 'color': "#ff4757"},
                            {'range': [30, 70], 'color': "#ffa502"},
                            {'range': [70, 100], 'color': "#26de81"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 70
                        }
                    }
                ))
                
                fig.update_layout(height=300)
                st.plotly_chart(fig, width='stretch')
                
                # Breakdown
                if 'disqualified' not in result['breakdown']:
                    st.markdown("### 📊 Détails du Score")
                    
                    breakdown_df = []
                    for key, value in result['breakdown'].items():
                        # Gérer les valeurs numériques et non-numériques
                        if isinstance(value, (int, float)):
                            breakdown_df.append({
                                'Critère': key.replace('_', ' ').title(),
                                'Score': value,
                                'Pourcentage': f"{value*100:.1f}%"
                            })
                        else:
                            # Pour les valeurs textuelles (ex: 'rules', 'hybrid')
                            breakdown_df.append({
                                'Critère': key.replace('_', ' ').title(),
                                'Score': '-',
                                'Pourcentage': str(value)
                            })
                    
                    st.dataframe(breakdown_df, width='stretch')
                
                # Skills manquantes
                if result['missing_skills']:
                    st.markdown("### 💡 Compétences Suggérées")
                    st.info("Pour améliorer le score, acquérir : " + ", ".join(result['missing_skills']))

# ============================================================================
# TAB 2 : GESTION DES TÂCHES
# ============================================================================
with tab2:
    st.subheader("🎯 Gestionnaire de Tâches")
    
    subtab1, subtab2 = st.tabs(["📋 Liste des Tâches", "➕ Créer une Tâche"])
    
    with subtab1:
        tm = load_task_manager()
        tasks = tm.get_all_tasks()
        
        for idx, task in enumerate(tasks):
            with st.expander(f"🎯 {task['name']}", expanded=False):
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.write(f"**Description:** {task['description']}")
                    st.write(f"**ID:** `{task['id']}`")
                    st.write(f"**Skills requis:** {', '.join(task['required_skills'])}")
                    if task['required_frameworks']:
                        st.write(f"**Frameworks:** {', '.join(task['required_frameworks'])}")
                    st.write(f"**Expérience:** {task['min_years']}-{task['preferred_years']} ans")
                    
                    # Afficher les poids
                    st.caption("**Pondération:**")
                    weights_str = " | ".join([f"{k}: {v*100:.0f}%" for k, v in task['weights'].items()])
                    st.caption(weights_str)
                
                with col2:
                    if st.button("🗑️ Supprimer", key=f"delete_task_{idx}_{task['id']}"):
                        tm.delete_task(task['id'])
                        st.success("Tâche supprimée!")
                        st.rerun()
    
    with subtab2:
        st.markdown("### ➕ Créer une Nouvelle Tâche")
        
        st.info("💡 **Conseils :** Définissez clairement les compétences requises vs préférées pour un scoring pertinent")
        
        with st.form("create_task_form"):
            new_name = st.text_input(
                "Nom de la tâche *", 
                placeholder="ex: Backend Developer Python",
                help="Nom unique et descriptif de la tâche"
            )
            
            new_desc = st.text_area(
                "Description *", 
                placeholder="Développer des APIs REST avec Python...",
                help="Description claire de ce que le candidat devra faire",
                height=100
            )
            
            all_skills = checkpoint['frequent_skills'] if checkpoint else []
            
            st.markdown("#### 📌 Compétences REQUISES")
            st.caption("⚠️ Sans ces compétences, le candidat sera disqualifié (score = 0%)")
            new_required = st.multiselect(
                "Sélectionnez les skills obligatoires", 
                all_skills, 
                key="new_req",
                help="Au moins une compétence requise est nécessaire"
            )
            
            st.markdown("#### 🌟 Compétences PRÉFÉRÉES (bonus)")
            st.caption("✨ Ces compétences améliorent le score mais ne sont pas obligatoires")
            new_preferred = st.multiselect(
                "Sélectionnez les skills bonus", 
                all_skills, 
                key="new_pref"
            )
            
            st.markdown("#### 🛠️ Frameworks REQUIS")
            st.caption("⚠️ Au moins un framework de cette liste est requis")
            new_frameworks = st.multiselect(
                "Sélectionnez les frameworks", 
                all_skills, 
                key="new_fw",
                help="Si vide, aucun framework n'est requis"
            )
            
            st.markdown("#### 🔧 Outils BONUS")
            new_tools = st.multiselect(
                "Sélectionnez les outils bonus", 
                all_skills, 
                key="new_tools"
            )
            
            st.markdown("#### 📅 Expérience")
            col1, col2 = st.columns(2)
            with col1:
                new_min_years = st.number_input(
                    "Minimum (ans) *", 
                    min_value=0, 
                    max_value=20, 
                    value=2,
                    help="Expérience minimum requise"
                )
            with col2:
                new_pref_years = st.number_input(
                    "Préférée (ans)", 
                    min_value=0, 
                    max_value=30, 
                    value=5,
                    help="Expérience idéale pour un score optimal"
                )
            
            st.markdown("---")
            submitted = st.form_submit_button("✅ Créer la Tâche", type="primary")
            
            if submitted:
                # Validation
                errors = []
                
                if not new_name or not new_name.strip():
                    errors.append("❌ Le nom de la tâche est obligatoire")
                
                if not new_desc or not new_desc.strip():
                    errors.append("❌ La description est obligatoire")
                
                if not new_required or len(new_required) == 0:
                    errors.append("❌ Au moins une compétence requise doit être sélectionnée")
                
                if new_min_years > new_pref_years:
                    errors.append("❌ L'expérience minimum ne peut pas être supérieure à l'expérience préférée")
                
                # Vérifier que le nom n'existe pas déjà
                tm = load_task_manager()
                task_id = new_name.lower().replace(' ', '_').replace('-', '_')
                if tm.get_task(task_id):
                    errors.append(f"❌ Une tâche avec ce nom existe déjà (ID: {task_id})")
                
                if errors:
                    for error in errors:
                        st.error(error)
                else:
                    # Création de la tâche
                    try:
                        tm.create_task(
                            name=new_name.strip(),
                            description=new_desc.strip(),
                            required_skills=new_required,
                            preferred_skills=new_preferred,
                            required_frameworks=new_frameworks,
                            preferred_tools=new_tools,
                            min_years=new_min_years,
                            preferred_years=new_pref_years
                        )
                        st.success(f"✅ Tâche '{new_name}' créée avec succès!")
                        st.balloons()
                        st.info("🔄 Rechargez la page pour voir la nouvelle tâche dans la liste")
                    except Exception as e:
                        st.error(f"❌ Erreur lors de la création : {str(e)}")

# ============================================================================
# TAB 3 : STATISTIQUES
# ============================================================================
with tab3:
    st.subheader("📈 Statistiques du Système")
    
    tm = load_task_manager()
    tasks = tm.get_all_tasks()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Tâches disponibles", len(tasks))
    
    with col2:
        model, checkpoint = load_ml_model()
        if checkpoint:
            st.metric("Skills dans le modèle", len(checkpoint['frequent_skills']))
    
    with col3:
        st.metric("Modèle ML", "✅ Chargé" if model else "❌ Non disponible")
