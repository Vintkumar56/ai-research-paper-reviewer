"""
File handling utilities for the research paper review system.
"""

import os
import json
import pickle
from typing import Dict, Any, Optional, List
from datetime import datetime
import hashlib


class FileHandler:
    """
    Utility class for handling file operations.
    """
    
    def __init__(self, base_dir: str = "data"):
        """
        Initialize the file handler.
        
        Args:
            base_dir: Base directory for file operations
        """
        self.base_dir = base_dir
        self._ensure_directories()
    
    def _ensure_directories(self) -> None:
        """
        Ensure necessary directories exist.
        """
        directories = [
            "papers",
            "papers/uploaded",
            "papers/processed", 
            "vector_store",
            "results",
            "cache",
            "logs"
        ]
        
        for directory in directories:
            dir_path = os.path.join(self.base_dir, directory)
            os.makedirs(dir_path, exist_ok=True)
    
    def save_uploaded_file(self, file_obj, filename: Optional[str] = None) -> str:
        """
        Save an uploaded file to the papers directory.
        
        Args:
            file_obj: The uploaded file object
            filename: Optional custom filename
            
        Returns:
            Path to the saved file
        """
        if filename is None:
            filename = file_obj.name
        
        # Generate unique filename to avoid conflicts
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_hash = hashlib.md5(str(file_obj.size).encode()).hexdigest()[:8]
        base_name, ext = os.path.splitext(filename)
        unique_filename = f"{base_name}_{timestamp}_{file_hash}{ext}"
        
        # Save to uploaded papers directory
        upload_dir = os.path.join(self.base_dir, "papers/uploaded")
        file_path = os.path.join(upload_dir, unique_filename)
        
        with open(file_path, "wb") as f:
            f.write(file_obj.getbuffer())
        
        return file_path
    
    def save_analysis_results(self, results: Dict[str, Any], paper_id: str) -> str:
        """
        Save analysis results to a JSON file.
        
        Args:
            results: Analysis results dictionary
            paper_id: Unique identifier for the paper
            
        Returns:
            Path to the saved results file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"analysis_{paper_id}_{timestamp}.json"
        
        results_dir = os.path.join(self.base_dir, "results")
        file_path = os.path.join(results_dir, filename)
        
        # Add metadata
        results['metadata'] = {
            'paper_id': paper_id,
            'timestamp': timestamp,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        return file_path
    
    def load_analysis_results(self, file_path: str) -> Dict[str, Any]:
        """
        Load analysis results from a JSON file.
        
        Args:
            file_path: Path to the results file
            
        Returns:
            Analysis results dictionary
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def save_processed_paper(self, paper_content: Dict[str, str], paper_id: str) -> str:
        """
        Save processed paper content.
        
        Args:
            paper_content: Dictionary of paper sections
            paper_id: Unique identifier for the paper
            
        Returns:
            Path to the saved processed paper
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"processed_{paper_id}_{timestamp}.json"
        
        processed_dir = os.path.join(self.base_dir, "papers/processed")
        file_path = os.path.join(processed_dir, filename)
        
        # Add metadata
        paper_content['metadata'] = {
            'paper_id': paper_id,
            'timestamp': timestamp,
            'processed_at': datetime.now().isoformat(),
            'sections': list(paper_content.keys())
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(paper_content, f, indent=2, ensure_ascii=False)
        
        return file_path
    
    def get_paper_history(self, paper_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get history of processed papers and analyses.
        
        Args:
            paper_id: Optional paper ID to filter by
            
        Returns:
            List of paper history entries
        """
        history = []
        
        # Scan results directory
        results_dir = os.path.join(self.base_dir, "results")
        if os.path.exists(results_dir):
            for filename in os.listdir(results_dir):
                if filename.endswith('.json'):
                    file_path = os.path.join(results_dir, filename)
                    try:
                        results = self.load_analysis_results(file_path)
                        metadata = results.get('metadata', {})
                        
                        if paper_id is None or metadata.get('paper_id') == paper_id:
                            history.append({
                                'file_path': file_path,
                                'filename': filename,
                                'paper_id': metadata.get('paper_id', ''),
                                'timestamp': metadata.get('timestamp', ''),
                                'saved_at': metadata.get('saved_at', '')
                            })
                    except Exception as e:
                        print(f"Error loading {filename}: {e}")
        
        # Sort by timestamp (newest first)
        history.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
        return history
    
    def delete_paper_data(self, paper_id: str) -> bool:
        """
        Delete all data associated with a paper.
        
        Args:
            paper_id: Paper ID to delete
            
        Returns:
            True if successful, False otherwise
        """
        deleted_count = 0
        
        # Delete from results directory
        results_dir = os.path.join(self.base_dir, "results")
        if os.path.exists(results_dir):
            for filename in os.listdir(results_dir):
                if paper_id in filename:
                    file_path = os.path.join(results_dir, filename)
                    try:
                        os.remove(file_path)
                        deleted_count += 1
                    except Exception as e:
                        print(f"Error deleting {file_path}: {e}")
        
        # Delete from processed papers directory
        processed_dir = os.path.join(self.base_dir, "papers/processed")
        if os.path.exists(processed_dir):
            for filename in os.listdir(processed_dir):
                if paper_id in filename:
                    file_path = os.path.join(processed_dir, filename)
                    try:
                        os.remove(file_path)
                        deleted_count += 1
                    except Exception as e:
                        print(f"Error deleting {file_path}: {e}")
        
        return deleted_count > 0
    
    def save_cache(self, key: str, data: Any, ttl_hours: int = 24) -> None:
        """
        Save data to cache with TTL.
        
        Args:
            key: Cache key
            data: Data to cache
            ttl_hours: Time to live in hours
        """
        cache_dir = os.path.join(self.base_dir, "cache")
        cache_file = os.path.join(cache_dir, f"{key}.pkl")
        
        cache_data = {
            'data': data,
            'created_at': datetime.now(),
            'ttl_hours': ttl_hours
        }
        
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f)
    
    def load_cache(self, key: str) -> Optional[Any]:
        """
        Load data from cache if not expired.
        
        Args:
            key: Cache key
            
        Returns:
            Cached data or None if expired/not found
        """
        cache_dir = os.path.join(self.base_dir, "cache")
        cache_file = os.path.join(cache_dir, f"{key}.pkl")
        
        if not os.path.exists(cache_file):
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            
            # Check if cache is expired
            created_at = cache_data['created_at']
            ttl_hours = cache_data['ttl_hours']
            
            if datetime.now() - created_at > timedelta(hours=ttl_hours):
                # Cache expired, remove it
                os.remove(cache_file)
                return None
            
            return cache_data['data']
        
        except Exception as e:
            print(f"Error loading cache {key}: {e}")
            return None
    
    def clear_cache(self) -> int:
        """
        Clear all cache files.
        
        Returns:
            Number of files deleted
        """
        cache_dir = os.path.join(self.base_dir, "cache")
        deleted_count = 0
        
        if os.path.exists(cache_dir):
            for filename in os.listdir(cache_dir):
                file_path = os.path.join(cache_dir, filename)
                try:
                    os.remove(file_path)
                    deleted_count += 1
                except Exception as e:
                    print(f"Error deleting cache file {filename}: {e}")
        
        return deleted_count
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """
        Get storage statistics.
        
        Returns:
            Dictionary with storage statistics
        """
        stats = {
            'total_files': 0,
            'total_size_mb': 0,
            'directories': {}
        }
        
        for root, dirs, files in os.walk(self.base_dir):
            dir_name = os.path.relpath(root, self.base_dir)
            stats['directories'][dir_name] = {
                'file_count': len(files),
                'size_mb': 0
            }
            
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    file_size = os.path.getsize(file_path)
                    stats['total_files'] += 1
                    stats['total_size_mb'] += file_size / (1024 * 1024)
                    stats['directories'][dir_name]['size_mb'] += file_size / (1024 * 1024)
                except Exception as e:
                    print(f"Error getting size for {file_path}: {e}")
        
        return stats
    
    def cleanup_old_files(self, days_old: int = 30) -> int:
        """
        Clean up files older than specified days.
        
        Args:
            days_old: Age threshold in days
            
        Returns:
            Number of files deleted
        """
        deleted_count = 0
        cutoff_time = datetime.now().timestamp() - (days_old * 24 * 3600)
        
        for root, dirs, files in os.walk(self.base_dir):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    file_mtime = os.path.getmtime(file_path)
                    if file_mtime < cutoff_time:
                        os.remove(file_path)
                        deleted_count += 1
                except Exception as e:
                    print(f"Error deleting old file {file_path}: {e}")
        
        return deleted_count
