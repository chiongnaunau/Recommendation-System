import os
import zipfile
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split

class MovieLensDataset:
    """
    Helper class to download and load the MovieLens dataset.
    """
    def __init__(self, data_dir='../data', dataset_type='ml-100k'):
        self.data_dir = data_dir
        self.dataset_type = dataset_type
        
        if dataset_type == 'ml-100k':
            self.url = 'https://files.grouplens.org/datasets/movielens/ml-100k.zip'
            self.extracted_folder = os.path.join(self.data_dir, 'ml-100k')
            self.data_file = os.path.join(self.extracted_folder, 'u.data')
            self.item_file = os.path.join(self.extracted_folder, 'u.item')
        elif dataset_type == 'ml-1m':
            self.url = 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'
            self.extracted_folder = os.path.join(self.data_dir, 'ml-1m')
            self.data_file = os.path.join(self.extracted_folder, 'ratings.dat')
            self.item_file = os.path.join(self.extracted_folder, 'movies.dat')
        else:
            raise ValueError(f"Unsupported dataset: {dataset_type}")

        self._download_and_extract()
        
    def _download_and_extract(self):
        """Downloads and extracts the dataset if it doesn't already exist."""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            
        if not os.path.exists(self.extracted_folder):
            print(f"Downloading {self.dataset_type}...")
            zip_path = os.path.join(self.data_dir, f"{self.dataset_type}.zip")
            urllib.request.urlretrieve(self.url, zip_path)
            print("Extracting...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)
            if os.path.exists(zip_path):
                os.remove(zip_path)
            print("Done.")

    def load_ratings(self):
        """Loads rating data and returns a pandas DataFrame."""
        if self.dataset_type == 'ml-100k':
            cols = ['user_id', 'item_id', 'rating', 'timestamp']
            df = pd.read_csv(self.data_file, sep='\t', names=cols, encoding='latin-1')
        else: # ml-1m
            cols = ['user_id', 'item_id', 'rating', 'timestamp']
            df = pd.read_csv(self.data_file, sep='::', names=cols, engine='python', encoding='latin-1')
        
        return df

    def load_items(self):
        """Loads item metadata, including genres."""
        if self.dataset_type == 'ml-100k':
            cols = ['item_id', 'title', 'release_date', 'video_release_date', 'imdb_url'] + [f'genre_{i}' for i in range(19)]
            df = pd.read_csv(self.item_file, sep='|', names=cols, encoding='latin-1')
            
            # Reconstruct genre names for Content-based filtering
            genres_names = ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", 
                            "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", 
                            "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
            
            def get_genres(row):
                genres = []
                for i, g_name in enumerate(genres_names):
                    if row[f'genre_{i}'] == 1:
                        genres.append(g_name)
                return "|".join(genres) if genres else "unknown"
                
            df['genres'] = df.apply(get_genres, axis=1)
            return df[['item_id', 'title', 'genres']]
            
        else:
            cols = ['item_id', 'title', 'genres']
            df = pd.read_csv(self.item_file, sep='::', names=cols, engine='python', encoding='latin-1')
            return df

def train_test_split_by_user(df, test_size=0.2, random_state=42):
    """
    Splits the dataset into train and test sets randomly.
    """
    train_data, test_data = train_test_split(df, test_size=test_size, random_state=random_state)
    return train_data, test_data
