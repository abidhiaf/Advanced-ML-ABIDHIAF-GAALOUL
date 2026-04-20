"""
Gestionnaire de tâches pour le Skill Match Predictor
Gère les définitions de tâches et le scoring basé sur règles
"""

import json
import os
from typing import Dict, List, Tuple

class TaskManager:
    """Gestionnaire de tâches avec scoring basé sur règles"""
    
    def __init__(self, filepath='tasks.json'):
        self.filepath = filepath
        self.tasks = self._load_tasks()
        
        # Si aucune tâche, créer une tâche par défaut
        if not self.tasks:
            self._create_default_tasks()
    
    def _load_tasks(self) -> Dict:
        """Charge les tâches depuis le fichier JSON"""
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data.get('tasks', {})
            except Exception as e:
                print(f"Erreur chargement tâches: {e}")
                return {}
        return {}
    
    def _save_tasks(self):
        """Sauvegarde les tâches dans le fichier JSON"""
        try:
            with open(self.filepath, 'w', encoding='utf-8') as f:
                json.dump({'tasks': self.tasks}, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Erreur sauvegarde tâches: {e}")
    
    def _create_default_tasks(self):
        """Crée des tâches par défaut"""
        default_task = {
            'id': 'web_fullstack',
            'name': 'Développeur Web Full-Stack',
            'required_languages': ['JavaScript', 'HTML/CSS', 'SQL'],
            'preferred_languages': ['TypeScript', 'Python'],
            'required_frameworks': ['React', 'Node.js'],
            'preferred_tools': ['Docker', 'Git'],
            'min_years': 2,
            'preferred_years': 5,
            'weights': {
                'experience': 0.30,
                'required_skills': 0.40,
                'frameworks': 0.20,
                'preferred_skills': 0.05,
                'tools': 0.05
            }
        }
        
        self.tasks['web_fullstack'] = default_task
        self._save_tasks()
    
    def get_task(self, task_id: str) -> Dict:
        """Récupère une tâche par son ID"""
        return self.tasks.get(task_id)
    
    def get_all_tasks(self) -> List[Dict]:
        """Retourne toutes les tâches"""
        return list(self.tasks.values())
    
    def create_task(self, name: str, required_languages: List[str],
                   preferred_languages: List[str] = None,
                   required_frameworks: List[str] = None,
                   preferred_tools: List[str] = None,
                   min_years: int = 0,
                   preferred_years: int = 3) -> str:
        """
        Crée une nouvelle tâche
        
        Returns:
            task_id (str)
        """
        # Générer un ID à partir du nom
        task_id = name.lower().replace(' ', '_').replace('-', '_')
        
        # Éviter les doublons
        counter = 1
        base_id = task_id
        while task_id in self.tasks:
            task_id = f"{base_id}_{counter}"
            counter += 1
        
        task = {
            'id': task_id,
            'name': name,
            'required_languages': required_languages,
            'preferred_languages': preferred_languages or [],
            'required_frameworks': required_frameworks or [],
            'preferred_tools': preferred_tools or [],
            'min_years': min_years,
            'preferred_years': preferred_years,
            'weights': {
                'experience': 0.30,
                'required_skills': 0.40,
                'frameworks': 0.20,
                'preferred_skills': 0.05,
                'tools': 0.05
            }
        }
        
        self.tasks[task_id] = task
        self._save_tasks()
        
        return task_id
    
    def delete_task(self, task_id: str) -> bool:
        """Supprime une tâche"""
        if task_id in self.tasks:
            del self.tasks[task_id]
            self._save_tasks()
            return True
        return False
    
    def calculate_task_score(self, task: Dict, user_skills: List[str], 
                            user_years: float) -> Tuple[float, Dict]:
        """
        Calcule le score d'un candidat pour une tâche
        
        Returns:
            (score, breakdown)
        """
        weights = task.get('weights', {
            'experience': 0.30,
            'required_skills': 0.40,
            'frameworks': 0.20,
            'preferred_skills': 0.05,
            'tools': 0.05
        })
        
        breakdown = {}
        total_score = 0.0
        
        # 1. Expérience (max 30%)
        min_years = task.get('min_years', 0)
        preferred_years = task.get('preferred_years', 3)
        
        if user_years < min_years:
            exp_score = 0.0
        elif user_years >= preferred_years:
            exp_score = weights['experience']
        else:
            # Proportionnel entre min et preferred
            ratio = (user_years - min_years) / (preferred_years - min_years)
            exp_score = weights['experience'] * (0.5 + 0.5 * ratio)
        
        breakdown['experience'] = exp_score
        total_score += exp_score
        
        # 2. Langages requis (max 40%)
        user_skills_set = set(user_skills)
        required_langs = set(task.get('required_languages', []))
        
        if required_langs:
            matched_required = len(required_langs & user_skills_set)
            total_required = len(required_langs)
            
            breakdown['matched_required'] = f"{matched_required}/{total_required}"
            
            if matched_required < total_required:
                # Proportionnel
                req_score = weights['required_skills'] * (matched_required / total_required)
            else:
                # Tous les langages requis présents
                req_score = weights['required_skills']
                
                # Bonus langages préférés
                preferred_langs = set(task.get('preferred_languages', []))
                if preferred_langs:
                    matched_preferred = len(preferred_langs & user_skills_set)
                    bonus = weights['preferred_skills'] * (matched_preferred / len(preferred_langs))
                    req_score += bonus
                    breakdown['preferred_skills'] = bonus
                else:
                    breakdown['preferred_skills'] = 0.0
            
            breakdown['required_skills'] = req_score
            total_score += req_score
        else:
            breakdown['required_skills'] = 0.0
            breakdown['matched_required'] = "0/0"
            breakdown['preferred_skills'] = 0.0
        
        # 3. Frameworks (max 20%)
        required_frameworks = set(task.get('required_frameworks', []))
        
        if required_frameworks:
            matched_frameworks = len(required_frameworks & user_skills_set)
            total_frameworks = len(required_frameworks)
            
            framework_score = weights['frameworks'] * (matched_frameworks / total_frameworks)
            breakdown['frameworks'] = framework_score
            total_score += framework_score
        else:
            breakdown['frameworks'] = 0.0
        
        # 4. Outils (max 5%)
        preferred_tools = set(task.get('preferred_tools', []))
        
        if preferred_tools:
            matched_tools = len(preferred_tools & user_skills_set)
            tools_score = weights['tools'] * (matched_tools / len(preferred_tools))
            breakdown['tools'] = tools_score
            total_score += tools_score
        else:
            breakdown['tools'] = 0.0
        
        return total_score, breakdown
