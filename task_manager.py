"""
Task Manager - Gestion des tâches personnalisées
"""

import json
import os
from typing import List, Dict, Optional
from datetime import datetime

class TaskManager:
    """Gestionnaire de tâches pour le matching de compétences"""
    
    def __init__(self, tasks_file='tasks.json'):
        self.tasks_file = tasks_file
        self.tasks = self._load_tasks()
    
    def _load_tasks(self) -> List[Dict]:
        """Charge les tâches depuis le fichier JSON"""
        if os.path.exists(self.tasks_file):
            with open(self.tasks_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            # Tâches par défaut
            return self._get_default_tasks()
    
    def _save_tasks(self):
        """Sauvegarde les tâches dans le fichier JSON"""
        with open(self.tasks_file, 'w', encoding='utf-8') as f:
            json.dump(self.tasks, f, indent=2, ensure_ascii=False)
    
    def _get_default_tasks(self) -> List[Dict]:
        """Tâches par défaut"""
        return [
            {
                "id": "web_fullstack",
                "name": "Développeur Web Full-Stack",
                "description": "Développer une application web complète (front + back)",
                "required_skills": ["JavaScript", "HTML/CSS", "SQL"],
                "preferred_skills": ["TypeScript", "Python"],
                "required_frameworks": ["React", "Node.js"],
                "preferred_tools": ["Docker", "Git"],
                "min_years": 2,
                "preferred_years": 5,
                "weights": {
                    "experience": 0.3,
                    "required_skills": 0.4,
                    "frameworks": 0.2,
                    "preferred_skills": 0.05,
                    "tools": 0.05
                },
                "created_at": "2026-04-19"
            },
            {
                "id": "data_scientist",
                "name": "Data Scientist",
                "description": "Analyser des données et créer des modèles ML",
                "required_skills": ["Python", "SQL"],
                "preferred_skills": ["R", "Scala"],
                "required_frameworks": [],  # Pas de framework obligatoire
                "preferred_tools": ["pandas", "scikit-learn", "TensorFlow", "PyTorch", "Jupyter"],
                "min_years": 2,
                "preferred_years": 4,
                "weights": {
                    "experience": 0.25,
                    "required_skills": 0.50,  # Plus de poids sur les skills
                    "frameworks": 0.0,
                    "preferred_skills": 0.10,
                    "tools": 0.15
                },
                "created_at": "2026-04-19"
            },
            {
                "id": "devops_engineer",
                "name": "DevOps Engineer",
                "description": "Infrastructure, CI/CD, automatisation",
                "required_skills": ["Bash/Shell (all shells)", "Python"],
                "preferred_skills": ["Go", "Ruby"],
                "required_frameworks": ["Docker", "Kubernetes"],
                "preferred_tools": ["Terraform", "Ansible", "Jenkins", "Git"],
                "min_years": 3,
                "preferred_years": 6,
                "weights": {
                    "experience": 0.35,
                    "required_skills": 0.25,
                    "frameworks": 0.25,
                    "preferred_skills": 0.05,
                    "tools": 0.10
                },
                "created_at": "2026-04-19"
            },
            {
                "id": "mobile_developer",
                "name": "Mobile Developer (iOS/Android)",
                "description": "Développer des applications mobiles natives",
                "required_skills": ["Swift", "Kotlin"],
                "preferred_skills": ["Dart", "Java"],
                "required_frameworks": [],
                "preferred_tools": ["Git", "Firebase"],
                "min_years": 2,
                "preferred_years": 4,
                "weights": {
                    "experience": 0.30,
                    "required_skills": 0.50,
                    "frameworks": 0.0,
                    "preferred_skills": 0.10,
                    "tools": 0.10
                },
                "created_at": "2026-04-19"
            }
        ]
    
    def create_task(self, 
                    name: str,
                    description: str,
                    required_skills: List[str],
                    preferred_skills: List[str] = None,
                    required_frameworks: List[str] = None,
                    preferred_tools: List[str] = None,
                    min_years: int = 2,
                    preferred_years: int = 5,
                    weights: Dict = None) -> Dict:
        """Créer une nouvelle tâche"""
        
        task_id = name.lower().replace(' ', '_').replace('-', '_')
        
        # Poids par défaut
        if weights is None:
            weights = {
                "experience": 0.30,
                "required_skills": 0.40,
                "frameworks": 0.15,
                "preferred_skills": 0.10,
                "tools": 0.05
            }
        
        task = {
            "id": task_id,
            "name": name,
            "description": description,
            "required_skills": required_skills,
            "preferred_skills": preferred_skills or [],
            "required_frameworks": required_frameworks or [],
            "preferred_tools": preferred_tools or [],
            "min_years": min_years,
            "preferred_years": preferred_years,
            "weights": weights,
            "created_at": datetime.now().strftime("%Y-%m-%d")
        }
        
        self.tasks.append(task)
        self._save_tasks()
        
        return task
    
    def get_task(self, task_id: str) -> Optional[Dict]:
        """Récupérer une tâche par ID"""
        for task in self.tasks:
            if task['id'] == task_id:
                return task
        return None
    
    def get_all_tasks(self) -> List[Dict]:
        """Récupérer toutes les tâches"""
        return self.tasks
    
    def update_task(self, task_id: str, updates: Dict) -> bool:
        """Mettre à jour une tâche"""
        for i, task in enumerate(self.tasks):
            if task['id'] == task_id:
                self.tasks[i].update(updates)
                self._save_tasks()
                return True
        return False
    
    def delete_task(self, task_id: str) -> bool:
        """Supprimer une tâche"""
        for i, task in enumerate(self.tasks):
            if task['id'] == task_id:
                self.tasks.pop(i)
                self._save_tasks()
                return True
        return False
    
    def calculate_score(self, 
                       user_skills: List[str],
                       years_experience: float,
                       task_id: str) -> Dict:
        """
        Calcul du score progressif pour une tâche donnée
        Plus indulgent : pas de disqualification binaire
        
        Returns:
            {
                'score': float (0-1),
                'breakdown': dict avec détails,
                'missing_skills': list
            }
        """
        task = self.get_task(task_id)
        if not task:
            raise ValueError(f"Task '{task_id}' not found")
        
        user_skills_set = set(user_skills)
        breakdown = {}
        
        # 1. Expérience - JAMAIS de disqualification totale
        exp_score = 0
        if years_experience < task['min_years']:
            # Pénalité mais pas 0
            ratio = years_experience / task['min_years']
            exp_score = task['weights']['experience'] * ratio * 0.5  # Max 50% si en dessous du min
        elif years_experience >= task['preferred_years']:
            exp_score = task['weights']['experience']
        else:
            ratio = (years_experience - task['min_years']) / (task['preferred_years'] - task['min_years'])
            exp_score = task['weights']['experience'] * (0.5 + 0.5 * ratio)
        
        breakdown['experience'] = exp_score
        
        # 2. Skills requises - SCORING PROGRESSIF
        required_skills_set = set(task['required_skills'])
        matched_required = required_skills_set & user_skills_set
        missing_required = list(required_skills_set - user_skills_set)
        
        if len(required_skills_set) > 0:
            # Score proportionnel au nombre de skills matchées
            match_ratio = len(matched_required) / len(required_skills_set)
            skills_score = task['weights']['required_skills'] * match_ratio
        else:
            skills_score = task['weights']['required_skills']
        
        breakdown['required_skills'] = skills_score
        breakdown['matched_required'] = f"{len(matched_required)}/{len(required_skills_set)}"
        
        # 3. Frameworks requis - SCORING PROGRESSIF
        frameworks_score = 0
        if task['required_frameworks']:
            required_frameworks_set = set(task['required_frameworks'])
            matched_frameworks = required_frameworks_set & user_skills_set
            
            if len(matched_frameworks) > 0:
                match_ratio = len(matched_frameworks) / len(required_frameworks_set)
                frameworks_score = task['weights']['frameworks'] * match_ratio
            # Sinon reste à 0 mais pas de disqualification
        
        breakdown['frameworks'] = frameworks_score
        
        # 4. Skills préférées (bonus)
        preferred_score = 0
        if task['preferred_skills']:
            preferred_skills_set = set(task['preferred_skills'])
            matched_preferred = preferred_skills_set & user_skills_set
            preferred_ratio = len(matched_preferred) / len(preferred_skills_set)
            preferred_score = task['weights']['preferred_skills'] * preferred_ratio
        
        breakdown['preferred_skills'] = preferred_score
        
        # 5. Outils bonus
        tools_score = 0
        if task['preferred_tools']:
            tools_set = set(task['preferred_tools'])
            matched_tools = tools_set & user_skills_set
            tools_ratio = len(matched_tools) / len(tools_set)
            tools_score = task['weights']['tools'] * tools_ratio
        
        breakdown['tools'] = tools_score
        
        # Score total
        total_score = exp_score + skills_score + frameworks_score + preferred_score + tools_score
        
        # Missing skills pour amélioration
        all_preferred = set(task.get('preferred_skills', [])) | set(task.get('preferred_tools', []))
        all_frameworks = set(task.get('required_frameworks', []))
        missing = list((required_skills_set | all_frameworks | all_preferred) - user_skills_set)
        
        return {
            'score': min(total_score, 1.0),
            'breakdown': breakdown,
            'missing_skills': missing,
            'critical_missing': missing_required  # Skills vraiment importantes
        }


# Test
if __name__ == "__main__":
    tm = TaskManager()
    
    print("="*80)
    print("📋 TÂCHES DISPONIBLES")
    print("="*80)
    
    for task in tm.get_all_tasks():
        print(f"\n✅ {task['name']} ({task['id']})")
        print(f"   {task['description']}")
        print(f"   Requis: {', '.join(task['required_skills'][:3])}...")
    
    print("\n" + "="*80)
    print("🧪 TEST DE SCORING")
    print("="*80)
    
    # Test 1
    result = tm.calculate_score(
        user_skills=['JavaScript', 'HTML/CSS', 'SQL', 'React'],
        years_experience=3,
        task_id='web_fullstack'
    )
    print(f"\n📊 Profil moyen:")
    print(f"   Score: {result['score']:.1%}")
    print(f"   Détails: {result['breakdown']}")
    
    # Test 2
    result = tm.calculate_score(
        user_skills=['JavaScript', 'TypeScript', 'HTML/CSS', 'SQL', 'React', 'Node.js', 'Docker', 'Git'],
        years_experience=8,
        task_id='web_fullstack'
    )
    print(f"\n📊 Profil senior:")
    print(f"   Score: {result['score']:.1%}")
    print(f"   Détails: {result['breakdown']}")
