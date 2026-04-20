"""
Module de gestion des candidats
Permet d'enregistrer, lister et comparer les candidats évalués
"""

import json
import uuid
from datetime import datetime
from typing import List, Dict, Optional
import os

class CandidateManager:
    """Gestionnaire de candidats avec persistance JSON"""
    
    def __init__(self, filepath='candidates.json'):
        self.filepath = filepath
        self.candidates = self._load_candidates()
    
    def _load_candidates(self) -> List[Dict]:
        """Charge les candidats depuis le fichier JSON"""
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data.get('candidates', [])
            except Exception as e:
                print(f"Erreur chargement candidats: {e}")
                return []
        return []
    
    def _save_candidates(self):
        """Sauvegarde les candidats dans le fichier JSON"""
        try:
            with open(self.filepath, 'w', encoding='utf-8') as f:
                json.dump({'candidates': self.candidates}, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Erreur sauvegarde candidats: {e}")
    
    def add_candidate(self, 
                     name: str,
                     skills: List[str],
                     years_experience: float,
                     task_id: str,
                     task_name: str,
                     score: float,
                     breakdown: Dict) -> str:
        """
        Ajoute un nouveau candidat
        
        Returns:
            candidate_id (str)
        """
        candidate_id = str(uuid.uuid4())[:8]
        
        candidate = {
            'id': candidate_id,
            'name': name,
            'skills': skills,
            'years_experience': years_experience,
            'task_id': task_id,
            'task_name': task_name,
            'score': score,
            'breakdown': breakdown,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self.candidates.append(candidate)
        self._save_candidates()
        
        return candidate_id
    
    def get_candidate(self, candidate_id: str) -> Optional[Dict]:
        """Récupère un candidat par son ID"""
        for candidate in self.candidates:
            if candidate['id'] == candidate_id:
                return candidate
        return None
    
    def get_all_candidates(self) -> List[Dict]:
        """Retourne tous les candidats"""
        return self.candidates
    
    def get_candidates_by_task(self, task_id: str) -> List[Dict]:
        """Retourne les candidats pour une tâche spécifique"""
        return [c for c in self.candidates if c['task_id'] == task_id]
    
    def delete_candidate(self, candidate_id: str) -> bool:
        """Supprime un candidat"""
        initial_length = len(self.candidates)
        self.candidates = [c for c in self.candidates if c['id'] != candidate_id]
        
        if len(self.candidates) < initial_length:
            self._save_candidates()
            return True
        return False
    
    def compare_candidates(self, candidate_ids: List[str]) -> List[Dict]:
        """
        Compare plusieurs candidats
        
        Returns:
            Liste des candidats avec infos de comparaison
        """
        candidates = []
        for cid in candidate_ids:
            candidate = self.get_candidate(cid)
            if candidate:
                candidates.append(candidate)
        
        # Trier par score décroissant
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        return candidates
    
    def get_statistics(self) -> Dict:
        """Statistiques globales"""
        if not self.candidates:
            return {
                'total': 0,
                'average_score': 0,
                'best_candidate': None,
                'tasks_count': {}
            }
        
        scores = [c['score'] for c in self.candidates]
        best = max(self.candidates, key=lambda x: x['score'])
        
        # Compter par tâche
        tasks_count = {}
        for c in self.candidates:
            task_name = c.get('task_name', 'Unknown')
            tasks_count[task_name] = tasks_count.get(task_name, 0) + 1
        
        return {
            'total': len(self.candidates),
            'average_score': sum(scores) / len(scores),
            'best_candidate': best,
            'tasks_count': tasks_count
        }


def format_candidate_for_display(candidate: Dict) -> str:
    """Formate un candidat pour l'affichage"""
    skills_str = ', '.join(candidate['skills'][:5])
    if len(candidate['skills']) > 5:
        skills_str += '...'
    
    return f"""**{candidate['name']}** (ID: {candidate['id']})
- Score: {candidate['score']*100:.1f}%
- Tâche: {candidate['task_name']}
- Compétences: {skills_str}
- Expérience: {candidate['years_experience']} ans
- Date: {candidate['timestamp']}
"""
