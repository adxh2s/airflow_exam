import os
import json
import requests
import pandas as pd
from datetime import datetime

class WeatherFetcher:
    """Gère l'extraction des données depuis l'API OpenWeatherMap."""
    
    def __init__(self, api_key: str, base_path: str = '/app/raw_files'):
        self.api_key = api_key
        self.base_path = base_path
        self.base_url = "https://api.openweathermap.org/data/2.5/weather"

    def fetch_and_save(self, cities: list):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M')
        filename = f"{timestamp}.json"
        full_path = os.path.join(self.base_path, filename)
        
        data_buffer = []
        
        for city in cities:
            try:
                response = requests.get(
                    self.base_url,
                    params={'q': city, 'appid': self.api_key}
                )
                response.raise_for_status()
                data_buffer.append(response.json())
            except Exception as e:
                print(f"Erreur pour {city}: {e}")

        # Sauvegarde atomique
        with open(full_path, 'w') as f:
            json.dump(data_buffer, f)
        
        print(f"Données sauvegardées dans {full_path}")

class DataTransformer:
    """Transforme les JSON bruts en CSV nettoyés."""
    
    def __init__(self, raw_path: str = '/app/raw_files', clean_path: str = '/app/clean_data'):
        self.raw_path = raw_path
        self.clean_path = clean_path

    def _files_to_df(self, files):
        dfs = []
        for f in files:
            file_path = os.path.join(self.raw_path, f)
            try:
                with open(file_path, 'r') as file:
                    data_temp = json.load(file)
                
                # Gestion des cas où le fichier contient une liste ou un dict unique
                if isinstance(data_temp, dict): 
                    data_temp = [data_temp]
                    
                for data_city in data_temp:
                    dfs.append({
                        'temperature': data_city['main']['temp'],
                        'city': data_city['name'],
                        'pression': data_city['main']['pressure'],
                        'date': f.replace('.json', '')
                    })
            except Exception as e:
                print(f"Skipping corrupted file {f}: {e}")
                
        return pd.DataFrame(dfs) if dfs else pd.DataFrame()

    def process(self, n_files: int = None, output_filename: str = 'data.csv'):
        all_files = sorted([f for f in os.listdir(self.raw_path) if f.endswith('.json')], reverse=True)
        
        if not all_files:
            print("Aucun fichier à traiter.")
            return

        selected_files = all_files[:n_files] if n_files else all_files
        df = self._files_to_df(selected_files)
        
        output_path = os.path.join(self.clean_path, output_filename)
        df.to_csv(output_path, index=False)
        print(f"Fichier généré : {output_path} avec {len(df)} lignes.")
