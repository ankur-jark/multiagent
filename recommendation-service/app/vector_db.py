"""
Vector Database setup using ChromaDB for job recommendations.
Creates embeddings for job data and stores them in a persistent vector database.
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path
import json

try:
    from .data_loader import JobData, load_nco_data
except ImportError:
    from data_loader import JobData, load_nco_data

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class JobVectorDB:
    """Vector database manager for job recommendations using ChromaDB"""
    
    def __init__(self, 
                 persist_directory: str = "./chroma_db",
                 collection_name: str = "jobs",
                 embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the vector database.
        
        Args:
            persist_directory: Directory to persist the ChromaDB data
            collection_name: Name of the collection to create/use
            embedding_model: Sentence transformer model for embeddings
        """
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        
        # Initialize ChromaDB client with persistent storage
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Initialize sentence transformer model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Get or create collection
        self.collection = self._get_or_create_collection()
        
        logger.info(f"Vector DB initialized with collection: {collection_name}")
    
    def _get_or_create_collection(self):
        """Get existing collection or create a new one"""
        try:
            # Try to get existing collection
            collection = self.client.get_collection(name=self.collection_name)
            logger.info(f"Found existing collection: {self.collection_name}")
            return collection
        except Exception as e:
            # Collection doesn't exist, create new one
            logger.info(f"Creating new collection: {self.collection_name}")
            collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Job recommendations collection"}
            )
            return collection
    
    def _create_job_embedding_text(self, job: JobData) -> str:
        """
        Create combined text for embedding from job data.
        
        Args:
            job: JobData object
            
        Returns:
            Combined text string for embedding
        """
        # Combine all relevant fields for embedding
        embedding_text = f"""
        Job Title: {job.nco_2015_title}
        O*NET Title: {job.onet_title}
        RIASEC Codes: {job.onet_riasec}
        ESCO Label: {job.esco_preferred_label}
        """
        
        return embedding_text.strip()
    
    def _create_job_metadata(self, job: JobData) -> Dict[str, Any]:
        """
        Create metadata dictionary for job data.
        
        Args:
            job: JobData object
            
        Returns:
            Metadata dictionary
        """
        return {
            "nco_2015_code": job.nco_2015_code,
            "nco_2015_title": job.nco_2015_title,
            "onet_title": job.onet_title,
            "onet_riasec": job.onet_riasec,
            "esco_preferred_label": job.esco_preferred_label,
            "job_type": "nco_job",
            "source": "NCO_ONET_mapping"
        }
    
    def add_jobs(self, jobs: List[JobData], batch_size: int = 100) -> None:
        """
        Add jobs to the vector database.
        
        Args:
            jobs: List of JobData objects
            batch_size: Number of jobs to process in each batch
        """
        logger.info(f"Adding {len(jobs)} jobs to vector database...")
        
        # Process jobs in batches
        for i in range(0, len(jobs), batch_size):
            batch = jobs[i:i + batch_size]
            self._add_job_batch(batch, i)
        
        logger.info(f"Successfully added {len(jobs)} jobs to vector database")
    
    def _add_job_batch(self, jobs: List[JobData], start_index: int) -> None:
        """
        Add a batch of jobs to the vector database.
        
        Args:
            jobs: List of JobData objects for this batch
            start_index: Starting index for this batch
        """
        logger.info(f"Processing batch {start_index // 100 + 1}: jobs {start_index} to {start_index + len(jobs) - 1}")
        
        # Prepare data for batch insertion
        ids = []
        documents = []
        metadatas = []
        embeddings = []
        
        for idx, job in enumerate(jobs):
            # Create unique ID
            job_id = f"job_{start_index + idx}_{job.nco_2015_code}"
            ids.append(job_id)
            
            # Create embedding text
            embedding_text = self._create_job_embedding_text(job)
            documents.append(embedding_text)
            
            # Create metadata
            metadata = self._create_job_metadata(job)
            metadatas.append(metadata)
            
            # Generate embedding
            embedding = self.embedding_model.encode(embedding_text).tolist()
            embeddings.append(embedding)
        
        # Add batch to collection
        try:
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings
            )
            logger.info(f"Successfully added batch of {len(jobs)} jobs")
        except Exception as e:
            logger.error(f"Error adding batch: {e}")
            raise
    
    def search_jobs(self, 
                   query: str, 
                   n_results: int = 10,
                   filter_metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for similar jobs based on query text.
        
        Args:
            query: Search query text
            n_results: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of search results with metadata and distances
        """
        logger.info(f"Searching for jobs with query: '{query}'")
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Search the collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                result = {
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                    "similarity": 1 - results["distances"][0][i]  # Convert distance to similarity
                }
                formatted_results.append(result)
        
        logger.info(f"Found {len(formatted_results)} results")
        return formatted_results
    
    def search_by_riasec(self, riasec_codes: str, n_results: int = 10) -> List[Dict[str, Any]]:
        """
        Search for jobs by RIASEC codes.
        
        Args:
            riasec_codes: RIASEC code string (e.g., "IRE")
            n_results: Number of results to return
            
        Returns:
            List of search results
        """
        query = f"RIASEC codes: {riasec_codes}"
        return self.search_jobs(query, n_results)
    
    def search_by_interest_cluster(self, cluster_keywords: List[str], n_results: int = 10) -> List[Dict[str, Any]]:
        """
        Search for jobs by interest cluster keywords.
        
        Args:
            cluster_keywords: List of keywords for the interest cluster
            n_results: Number of results to return
            
        Returns:
            List of search results
        """
        query = f"Interest areas: {', '.join(cluster_keywords)}"
        return self.search_jobs(query, n_results)
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "total_jobs": count,
                "embedding_model": self.embedding_model_name,
                "persist_directory": str(self.persist_directory)
            }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"error": str(e)}
    
    def reset_collection(self) -> None:
        """Reset the collection (delete all data)"""
        logger.warning(f"Resetting collection: {self.collection_name}")
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self._get_or_create_collection()
            logger.info("Collection reset successfully")
        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            raise


def setup_vector_database(data_file_path: Optional[str] = None, 
                         reset: bool = False) -> JobVectorDB:
    """
    Setup the vector database with job data.
    
    Args:
        data_file_path: Path to NCO_ONET.xlsx file (optional)
        reset: Whether to reset the collection before adding data
        
    Returns:
        JobVectorDB instance
    """
    logger.info("Setting up vector database...")
    
    # Initialize vector database
    vector_db = JobVectorDB()
    
    # Reset collection if requested
    if reset:
        vector_db.reset_collection()
    
    # Check if collection is empty
    stats = vector_db.get_collection_stats()
    if stats.get("total_jobs", 0) > 0 and not reset:
        logger.info(f"Collection already contains {stats['total_jobs']} jobs")
        return vector_db
    
    # Load job data
    logger.info("Loading job data...")
    jobs = load_nco_data(data_file_path)
    logger.info(f"Loaded {len(jobs)} jobs")
    
    # Add jobs to vector database
    vector_db.add_jobs(jobs)
    
    # Get final stats
    final_stats = vector_db.get_collection_stats()
    logger.info(f"Vector database setup complete: {final_stats}")
    
    return vector_db


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Setup vector database for job recommendations")
    parser.add_argument("--reset", action="store_true", help="Reset the collection before adding data")
    parser.add_argument("--data-file", type=str, help="Path to NCO_ONET.xlsx file")
    args = parser.parse_args()
    
    # Setup vector database
    vector_db = setup_vector_database(
        data_file_path=args.data_file,
        reset=args.reset
    )
    
    # Test search functionality
    print("\n" + "="*50)
    print("TESTING VECTOR DATABASE SEARCH")
    print("="*50)
    
    # Test RIASEC search
    print("\n--- RIASEC Search Test ---")
    riasec_results = vector_db.search_by_riasec("IRE", n_results=3)
    for i, result in enumerate(riasec_results, 1):
        print(f"{i}. {result['metadata']['nco_2015_title']}")
        print(f"   Similarity: {result['similarity']:.3f}")
        print(f"   RIASEC: {result['metadata']['onet_riasec']}")
    
    # Test interest cluster search
    print("\n--- Interest Cluster Search Test ---")
    cluster_results = vector_db.search_by_interest_cluster(
        ["technology", "programming", "software"], 
        n_results=3
    )
    for i, result in enumerate(cluster_results, 1):
        print(f"{i}. {result['metadata']['nco_2015_title']}")
        print(f"   Similarity: {result['similarity']:.3f}")
        print(f"   O*NET: {result['metadata']['onet_title']}")
    
    # Test general search
    print("\n--- General Search Test ---")
    general_results = vector_db.search_jobs("mechanical engineering", n_results=3)
    for i, result in enumerate(general_results, 1):
        print(f"{i}. {result['metadata']['nco_2015_title']}")
        print(f"   Similarity: {result['similarity']:.3f}")
        print(f"   ESCO: {result['metadata']['esco_preferred_label']}")
    
    # Show collection stats
    print(f"\n--- Collection Statistics ---")
    stats = vector_db.get_collection_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")
