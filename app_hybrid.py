"""
Application Streamlit - Skill Match Predictor
Version complète avec système hybride et gestion des candidats

Ahmed Abidhiaf & Alaeddine Gaaloul
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from task_manager import TaskManager
from candidate_manager import CandidateManager, format_candidate_for_display
import plotly.graph_objects as go

# Configuration de la page
st.set_page_config(
    page_title="Skill Match Predictor",
    page_icon="🎯",
    layout="wide"
)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if 'last_result' not in st.session_state:
    st.session_state.last_result = None
if 'last_skills' not in st.session_state:
    st.session_state.last_skills = []
if 'last_years' not in st.session_state:
    st.session_state.last_years = 0
if 'last_task' not in st.session_state:
    st.session_state.last_task = None

# ============================================================================
# LOAD MODEL
# ============================================================================

@st.cache_resource
def load_model():
    """Charge le modèle PyTorch"""
    try:
        checkpoint = torch.load('skill_match_model.pth', map_location='cpu', weights_only=False)
        
        input_size = checkpoint['input_size']
        frequent_skills = checkpoint['frequent_skills']
        scaler_mean = checkpoint['scaler_mean']
        scaler_scale = checkpoint['scaler_scale']
        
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
        
        model = SkillMatchNet(input_size)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, frequent_skills, scaler_mean, scaler_scale
        
    except Exception as e:
        st.error(f"Erreur chargement modèle: {e}")
        return None, None, None, None

model, frequent_skills, scaler_mean, scaler_scale = load_model()

# Liste des compétences
ALL_SKILLS = frequent_skills if frequent_skills else []

# ============================================================================
# TASK MANAGER
# ============================================================================

task_manager = TaskManager()

# ============================================================================
# CANDIDATE MANAGER
# ============================================================================

candidate_manager = CandidateManager()

# ============================================================================
# EVALUATION FUNCTION
# ============================================================================

def evaluate_candidate(user_skills, user_years, task_id, model, task_manager, 
                       frequent_skills, scaler_mean, scaler_scale):
    """
    Évalue un candidat avec le système hybride
    
    Returns:
        dict avec score, breakdown, missing_skills
    """
    task = task_manager.get_task(task_id)
    
    if not task:
        return {'score': 0, 'breakdown': {}, 'missing_skills': []}
    
    # Score basé sur les règles
    rules_score, breakdown = task_manager.calculate_task_score(task, user_skills, user_years)
    
    # Score ML
    ml_score = 0.0
    if model and frequent_skills:
        try:
            user_skills_set = set(user_skills)
            skills_vector = [1 if skill in user_skills_set else 0 for skill in frequent_skills]
            years_norm = (user_years - scaler_mean) / scaler_scale
            features = torch.FloatTensor([skills_vector + [years_norm]])
            
            with torch.no_grad():
                ml_score = model(features).item()
        except Exception as e:
            st.warning(f"Erreur ML: {e}")
            ml_score = 0.0
    
    # Score hybride
    hybrid_score = 0.6 * rules_score + 0.4 * ml_score
    
    # Score final (stratégie adaptive)
    final_score = max(rules_score, hybrid_score)
    
    # Mettre à jour le breakdown
    breakdown['ml_score'] = ml_score
    breakdown['hybrid_score'] = hybrid_score
    breakdown['final_strategy'] = 'rules' if final_score == rules_score else 'hybrid'
    
    # Compétences manquantes
    required = set(task.get('required_languages', []) + task.get('required_frameworks', []))
    user_set = set(user_skills)
    missing = list(required - user_set)
    
    return {
        'score': final_score,
        'breakdown': breakdown,
        'missing_skills': missing
    }

# ============================================================================
# INTERFACE
# ============================================================================

st.title("🎯 Skill Match Predictor")
st.markdown("**AI-powered developer skill assessment system**")
st.markdown("---")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Évaluation", 
    "📋 Gérer les Tâches", 
    "📊 Statistiques",
    "👥 Candidats"
])

# ============================================================================
# TAB 1 : ÉVALUATION
# ============================================================================

with tab1:
    st.header("🎯 Évaluation de Candidat")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_skills = st.multiselect(
            "Compétences du candidat",
            options=ALL_SKILLS,
            default=[],
            key="skills_select",
            help="Sélectionnez toutes les compétences du candidat"
        )
    
    with col2:
        years_experience = st.slider(
            "Années d'expérience",
            min_value=0,
            max_value=30,
            value=3,
            key="years_slider"
        )
    
    # Sélection de la tâche
    tasks = task_manager.get_all_tasks()
    task_options = {task['name']: task['id'] for task in tasks}
    
    selected_task_name = st.selectbox(
        "Tâche à évaluer",
        options=list(task_options.keys()),
        key="task_select"
    )
    selected_task = task_options[selected_task_name]
    
    # Bouton voir les requirements
    if st.button("📋 Voir les Requirements", type="secondary"):
        task_details = task_manager.get_task(selected_task)
        
        if task_details:
            st.markdown("---")
            st.markdown(f"### 📄 Détails du poste : {task_details['name']}")
            
            # Carte avec les infos
            with st.container():
                st.markdown("#### 🎯 Compétences Requises")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Langages (Requis):**")
                    for lang in task_details.get('required_languages', []):
                        st.markdown(f"• ✅ {lang}")
                    
                    if task_details.get('preferred_languages'):
                        st.markdown("**Langages (Bonus):**")
                        for lang in task_details.get('preferred_languages', []):
                            st.markdown(f"• ⭐ {lang}")
                
                with col2:
                    st.markdown("**Frameworks (Requis):**")
                    frameworks = task_details.get('required_frameworks', [])
                    if frameworks:
                        for fw in frameworks:
                            st.markdown(f"• ✅ {fw}")
                    else:
                        st.markdown("• Aucun requis")
                    
                    if task_details.get('preferred_tools'):
                        st.markdown("**Outils (Bonus):**")
                        for tool in task_details.get('preferred_tools', []):
                            st.markdown(f"• ⭐ {tool}")
                
                st.markdown("---")
                
                # Expérience
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "Expérience Minimale",
                        f"{task_details.get('min_years', 0)} ans"
                    )
                with col2:
                    st.metric(
                        "Expérience Préférée",
                        f"{task_details.get('preferred_years', 3)} ans"
                    )
                
                # Pondération
                st.markdown("---")
                st.markdown("#### ⚖️ Pondération des Critères")
                
                weights = task_details.get('weights', {})
                
                weight_data = [
                    {"Critère": "Expérience", "Poids": f"{weights.get('experience', 0)*100:.0f}%"},
                    {"Critère": "Compétences Requises", "Poids": f"{weights.get('required_skills', 0)*100:.0f}%"},
                    {"Critère": "Frameworks", "Poids": f"{weights.get('frameworks', 0)*100:.0f}%"},
                    {"Critère": "Compétences Bonus", "Poids": f"{weights.get('preferred_skills', 0)*100:.0f}%"},
                    {"Critère": "Outils", "Poids": f"{weights.get('tools', 0)*100:.0f}%"},
                ]
                
                st.table(weight_data)
                
                # Description du profil idéal
                st.markdown("---")
                st.markdown("#### 👤 Profil Idéal")
                
                ideal_profile = f"""
Le candidat idéal pour ce poste possède :
- **Langages requis :** {', '.join(task_details.get('required_languages', []))}
- **Frameworks requis :** {', '.join(task_details.get('required_frameworks', [])) if task_details.get('required_frameworks') else 'Aucun'}
- **Expérience :** Au moins {task_details.get('min_years', 0)} ans, idéalement {task_details.get('preferred_years', 3)} ans ou plus
- **Bonus :** Connaissance de {', '.join(task_details.get('preferred_languages', []) + task_details.get('preferred_tools', []))} serait un plus
                """
                
                st.info(ideal_profile)
            
            st.markdown("---")
 
 
    # Bouton de prédiction
    if st.button("🔮 Prédire", type="primary"):
        
        if not selected_skills:
            st.error("❌ Veuillez sélectionner au moins une compétence")
        else:
            # Évaluation
            result = evaluate_candidate(
                user_skills=selected_skills,
                user_years=years_experience,
                task_id=selected_task,
                model=model,
                task_manager=task_manager,
                frequent_skills=frequent_skills,
                scaler_mean=scaler_mean,
                scaler_scale=scaler_scale
            )
            
            # Sauvegarder dans session_state
            st.session_state.last_result = result
            st.session_state.last_skills = selected_skills
            st.session_state.last_years = years_experience
            st.session_state.last_task = selected_task
            
            # Affichage du résultat
            st.markdown("---")
            st.markdown("### 🎯 Résultat de l'évaluation")
            
            score = result['score']
            score_pct = score * 100
            threshold = 70.0
            delta = score_pct - threshold
            
            # Jauge de score
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                st.markdown(f"<h1 style='text-align: center; font-size: 72px;'>{score_pct:.1f}</h1>", 
                           unsafe_allow_html=True)
                
                delta_color = "red" if delta < 0 else "green"
                delta_icon = "▼" if delta < 0 else "▲"
                st.markdown(f"<p style='text-align: center; color: {delta_color}; font-size: 24px;'>{delta_icon} {delta:.1f}</p>", 
                           unsafe_allow_html=True)
            
            with col2:
                st.markdown("### Score")
                if score_pct >= 70:
                    st.success("✅ Qualifié")
                elif score_pct >= 50:
                    st.warning("⚠️ Moyen")
                else:
                    st.error("❌ Non qualifié")
            
            with col3:
                st.markdown("### Seuil")
                st.info(f"🎯 {threshold}%")
            
            # Détails du breakdown
            st.markdown("---")
            st.markdown("### 📊 Détails du Score")
            
            breakdown = result['breakdown']
            
            breakdown_data = []
            for key, value in breakdown.items():
                if key == 'matched_required':
                    breakdown_data.append({
                        'Critère': 'Matched Required',
                        'Score': '-',
                        'Pourcentage': value
                    })
                elif isinstance(value, (int, float)):
                    breakdown_data.append({
                        'Critère': key.replace('_', ' ').title(),
                        'Score': f"{value:.3f}" if value < 1 else f"{value:.1f}",
                        'Pourcentage': f"{value*100:.1f}%" if value < 1 else value
                    })
                else:
                    breakdown_data.append({
                        'Critère': key.replace('_', ' ').title(),
                        'Score': '-',
                        'Pourcentage': str(value)
                    })
            
            st.table(breakdown_data)
            
            # Compétences manquantes
            if result['missing_skills']:
                st.markdown("### ❌ Compétences manquantes")
                st.error(", ".join(result['missing_skills']))
    
    # ========================================================================
    # ENREGISTREMENT DU CANDIDAT (en dehors du bloc if button)
    # ========================================================================
    
    if st.session_state.last_result is not None:
        st.markdown("---")
        st.subheader("💾 Enregistrer ce candidat")
        
        candidate_name = st.text_input(
            "Nom du candidat",
            placeholder="Ex: Jean Dupont",
            key="candidate_name"
        )
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            if st.button("📝 Enregistrer", type="secondary"):
                if not candidate_name or candidate_name.strip() == "":
                    st.error("❌ Veuillez entrer un nom")
                else:
                    try:
                        result = st.session_state.last_result
                        task_name = task_manager.get_task(st.session_state.last_task)['name']
                        
                        candidate_id = candidate_manager.add_candidate(
                            name=candidate_name.strip(),
                            skills=st.session_state.last_skills,
                            years_experience=st.session_state.last_years,
                            task_id=st.session_state.last_task,
                            task_name=task_name,
                            score=result['score'],
                            breakdown=result['breakdown']
                        )
                        st.success(f"✅ Candidat enregistré avec l'ID: {candidate_id}")
                        st.balloons()
                    except Exception as e:
                        st.error(f"❌ Erreur: {e}")

# ============================================================================
# TAB 2 : GESTION DES TÂCHES
# ============================================================================

with tab2:
    st.header("📋 Gestion des Tâches")
    
    subtab1, subtab2 = st.tabs(["📋 Liste des Tâches", "➕ Créer une Tâche"])
    
    with subtab1:
        st.subheader("Tâches disponibles")
        
        tasks = task_manager.get_all_tasks()
        
        if not tasks:
            st.info("Aucune tâche disponible")
        else:
            for task in tasks:
                with st.expander(f"**{task['name']}**", expanded=False):
                    st.write(f"**ID:** `{task['id']}`")
                    st.write(f"**Langages requis:** {', '.join(task.get('required_languages', []))}")
                    st.write(f"**Frameworks requis:** {', '.join(task.get('required_frameworks', []))}")
                    st.write(f"**Expérience min:** {task.get('min_years', 0)} ans")
                    
                    if st.button(f"🗑️ Supprimer", key=f"delete_{task['id']}"):
                        if task_manager.delete_task(task['id']):
                            st.success("✅ Tâche supprimée")
                            st.rerun()
    
    with subtab2:
        st.subheader("Créer une nouvelle tâche")
        
        task_name = st.text_input("Nom de la tâche", key="new_task_name")
        
        col1, col2 = st.columns(2)
        
        with col1:
            req_langs = st.multiselect(
                "Langages requis",
                options=ALL_SKILLS,
                key="req_langs"
            )
            
            req_frameworks = st.multiselect(
                "Frameworks requis",
                options=ALL_SKILLS,
                key="req_frameworks"
            )
        
        with col2:
            pref_langs = st.multiselect(
                "Langages préférés (bonus)",
                options=ALL_SKILLS,
                key="pref_langs"
            )
            
            tools = st.multiselect(
                "Outils (bonus)",
                options=ALL_SKILLS,
                key="tools"
            )
        
        min_years = st.number_input("Expérience minimale (ans)", min_value=0, max_value=30, value=2)
        pref_years = st.number_input("Expérience préférée (ans)", min_value=0, max_value=30, value=5)
        
        if st.button("➕ Créer la tâche", type="primary"):
            if not task_name:
                st.error("❌ Nom requis")
            elif not req_langs:
                st.error("❌ Au moins un langage requis")
            else:
                task_id = task_manager.create_task(
                    name=task_name,
                    required_languages=req_langs,
                    preferred_languages=pref_langs,
                    required_frameworks=req_frameworks,
                    preferred_tools=tools,
                    min_years=min_years,
                    preferred_years=pref_years
                )
                st.success(f"✅ Tâche créée: {task_id}")
                st.rerun()

# ============================================================================
# TAB 3 : STATISTIQUES
# ============================================================================

with tab3:
    st.header("📊 Statistiques du Système")
    
    tasks = task_manager.get_all_tasks()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Tâches disponibles", len(tasks))
    
    with col2:
        st.metric("Compétences reconnues", len(ALL_SKILLS))
    
    with col3:
        status = "✅ Chargé" if model else "❌ Erreur"
        st.metric("Modèle ML", status)

# ============================================================================
# TAB 4 : CANDIDATS
# ============================================================================

with tab4:
    st.header("👥 Gestion des Candidats")
    
    subtab1, subtab2, subtab3 = st.tabs([
        "📋 Liste des Candidats",
        "⚖️ Comparer",
        "📊 Statistiques"
    ])
    
    # ========================================================================
    # SOUS-TAB 1 : LISTE
    # ========================================================================
    
    with subtab1:
        st.subheader("📋 Liste de tous les candidats")
        
        candidates = candidate_manager.get_all_candidates()
        
        if not candidates:
            st.info("Aucun candidat enregistré.")
        else:
            st.write(f"**Total: {len(candidates)} candidat(s)**")
            
            # Filtres
            col1, col2 = st.columns(2)
            
            with col1:
                task_filter = st.selectbox(
                    "Filtrer par tâche",
                    ["Toutes"] + list(set(c['task_name'] for c in candidates)),
                    key="task_filter_list"
                )
            
            with col2:
                sort_by = st.selectbox(
                    "Trier par",
                    ["Score (décroissant)", "Score (croissant)", "Date (récent)", "Nom"],
                    key="sort_by"
                )
            
            # Appliquer filtres
            filtered = candidates
            if task_filter != "Toutes":
                filtered = [c for c in filtered if c['task_name'] == task_filter]
            
            # Appliquer tri
            if sort_by == "Score (décroissant)":
                filtered.sort(key=lambda x: x['score'], reverse=True)
            elif sort_by == "Score (croissant)":
                filtered.sort(key=lambda x: x['score'])
            elif sort_by == "Date (récent)":
                filtered.sort(key=lambda x: x['timestamp'], reverse=True)
            elif sort_by == "Nom":
                filtered.sort(key=lambda x: x['name'])
            
            st.markdown("---")
            
            # Afficher
            for i, candidate in enumerate(filtered):
                score_pct = candidate['score'] * 100
                color = "🟢" if score_pct >= 70 else "🟡" if score_pct >= 50 else "🔴"
                
                with st.expander(
                    f"{color} **{candidate['name']}** - {score_pct:.1f}% - {candidate['task_name']}",
                    expanded=(i == 0)
                ):
                    col1, col2, col3 = st.columns([2, 2, 1])
                    
                    with col1:
                        st.write("**Informations**")
                        st.write(f"• ID: `{candidate['id']}`")
                        st.write(f"• Expérience: {candidate['years_experience']} ans")
                        st.write(f"• Date: {candidate['timestamp']}")
                    
                    with col2:
                        st.write("**Compétences**")
                        skills_str = ', '.join(candidate['skills'][:8])
                        if len(candidate['skills']) > 8:
                            skills_str += f" +{len(candidate['skills']) - 8}"
                        st.write(skills_str)
                    
                    with col3:
                        st.metric("Score", f"{score_pct:.1f}%")
                    
                    # Breakdown
                    st.markdown("**Détails:**")
                    breakdown = candidate['breakdown']
                    
                    details = []
                    for key, value in breakdown.items():
                        if isinstance(value, (int, float)) and key != 'matched_required':
                            details.append({
                                'Critère': key.replace('_', ' ').title(),
                                'Score': f"{value:.3f}",
                                'Pct': f"{value*100:.1f}%"
                            })
                    
                    if details:
                        st.table(details)
                    
                    if st.button(f"🗑️ Supprimer", key=f"del_cand_{candidate['id']}"):
                        if candidate_manager.delete_candidate(candidate['id']):
                            st.success("✅ Supprimé")
                            st.rerun()
    
    # ========================================================================
    # SOUS-TAB 2 : COMPARAISON
    # ========================================================================
    
    with subtab2:
        st.subheader("⚖️ Comparer des candidats")
        
        candidates = candidate_manager.get_all_candidates()
        
        if len(candidates) < 2:
            st.info("Minimum 2 candidats requis.")
        else:
            candidate_options = {
                f"{c['name']} ({c['task_name']}, {c['score']*100:.1f}%)": c['id'] 
                for c in candidates
            }
            
            selected_for_comparison = st.multiselect(
                "Sélectionnez 2 ou 3 candidats",
                options=list(candidate_options.keys()),
                max_selections=3,
                key="compare_select"
            )
            
            if len(selected_for_comparison) >= 2:
                selected_ids = [candidate_options[name] for name in selected_for_comparison]
                compared = candidate_manager.compare_candidates(selected_ids)
                
                st.markdown("---")
                st.subheader("📊 Résultats")
                
                # Tableau comparatif
                cols = st.columns(len(compared))
                
                for i, candidate in enumerate(compared):
                    with cols[i]:
                        if i == 0:
                            st.markdown("### 🏆")
                        
                        st.markdown(f"### {candidate['name']}")
                        st.metric("Score", f"{candidate['score']*100:.1f}%")
                        st.write(f"**Exp:** {candidate['years_experience']} ans")
                        st.write(f"**Tâche:** {candidate['task_name']}")
                        st.write(f"**Skills:** {len(candidate['skills'])}")
                
                # Graphique radar
                st.markdown("---")
                st.subheader("📈 Comparaison visuelle")
                
                categories = ['Expérience', 'Skills Requis', 'Frameworks', 'Skills Préf.', 'Outils']
                
                fig = go.Figure()
                
                for candidate in compared:
                    breakdown = candidate['breakdown']
                    values = [
                        breakdown.get('experience', 0) * 100,
                        breakdown.get('required_skills', 0) * 100,
                        breakdown.get('frameworks', 0) * 100,
                        breakdown.get('preferred_skills', 0) * 100,
                        breakdown.get('tools', 0) * 100
                    ]
                    
                    fig.add_trace(go.Scatterpolar(
                        r=values,
                        theta=categories,
                        fill='toself',
                        name=candidate['name']
                    ))
                
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    showlegend=True,
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Recommandation
                best = compared[0]
                st.success(f"🏆 **Meilleur:** {best['name']} avec {best['score']*100:.1f}%")
    
    # ========================================================================
    # SOUS-TAB 3 : STATISTIQUES
    # ========================================================================
    
    with subtab3:
        st.subheader("📊 Statistiques globales")
        
        stats = candidate_manager.get_statistics()
        
        if stats['total'] == 0:
            st.info("Aucune donnée.")
        else:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total", stats['total'])
            
            with col2:
                st.metric("Moy", f"{stats['average_score']*100:.1f}%")
            
            with col3:
                best = stats['best_candidate']
                st.metric("Best", f"{best['score']*100:.1f}%")
            
            st.markdown("---")
            st.subheader("🏆 Meilleur candidat")
            st.write(format_candidate_for_display(best))
            
            st.markdown("---")
            st.subheader("📈 Distribution par tâche")
            
            tasks_count = stats['tasks_count']
            
            fig = go.Figure(data=[
                go.Bar(x=list(tasks_count.keys()), y=list(tasks_count.values()))
            ])
            fig.update_layout(title="Candidats par tâche", height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            st.subheader("📊 Distribution des scores")
            
            candidates = candidate_manager.get_all_candidates()
            scores = [c['score'] * 100 for c in candidates]
            
            fig = go.Figure(data=[go.Histogram(x=scores, nbinsx=10)])
            fig.update_layout(
                title="Distribution des scores",
                xaxis_title="Score (%)",
                yaxis_title="Nombre",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("**Skill Match Predictor** | Ahmed Abidhiaf & Alaeddine Gaaloul | Aivancity 2026")
