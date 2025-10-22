"""
Data loader for NCO_ONET.xlsx file.
Loads job data from Excel file and filters for successful mappings.
"""

import pandas as pd
from typing import List, Optional, Dict, Tuple, Set
from pydantic import BaseModel, Field, ConfigDict
from pathlib import Path
import re


class JobData(BaseModel):
    """Pydantic model for job data from NCO_ONET.xlsx"""
    
    nco_2015_code: str = Field(..., description="NCO 2015 job code")
    nco_2015_title: str = Field(..., description="NCO 2015 job title")
    onet_title: str = Field(..., description="O*NET job title")
    onet_riasec: str = Field(..., description="O*NET RIASEC codes")
    esco_preferred_label: str = Field(..., description="ESCO preferred job label")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "nco_2015_code": "2512",
                "nco_2015_title": "Software Developer",
                "onet_title": "Software Developers, Applications",
                "onet_riasec": "I, R, A",
                "esco_preferred_label": "Software Developer"
            }
        }
    )


class NCODataLoader:
    """Data loader for NCO_ONET.xlsx file"""
    
    def __init__(self, file_path: Optional[str] = None):
        """
        Initialize the data loader.
        
        Args:
            file_path: Path to the NCO_ONET.xlsx file. If None, uses default location.
        """
        if file_path is None:
            # Default to the file next to .env (in the recommendation-service directory)
            self.file_path = Path(__file__).parent.parent / "NCO_ONET.xlsx"
        else:
            self.file_path = Path(file_path)
    
    def load_data(self) -> List[JobData]:
        """
        Load and filter job data from the Excel file.
        
        Returns:
            List of JobData objects with successful mappings only.
            
        Raises:
            FileNotFoundError: If the Excel file is not found.
            ValueError: If required columns are missing.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Excel file not found at: {self.file_path}")
        
        # Load the Excel file
        df = pd.read_excel(self.file_path)
        
        # Check if required columns exist
        required_columns = [
            'NCO_2015_Code', 'NCO_2015_Title', 'O*NET_Title', 
            'O*NET_RIASEC', 'ESCO_Preferred_Label', 'NCO_Processing_Status'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Filter for successful mappings only
        successful_df = df[df['NCO_Processing_Status'] == 'SUCCESS'].copy()
        
        # Keep only essential fields and clean the data
        filtered_df = successful_df[required_columns[:-1]].copy()  # Exclude NCO_Processing_Status
        
        # Clean data - remove rows with missing essential information
        filtered_df = filtered_df.dropna(subset=[
            'NCO_2015_Code', 'NCO_2015_Title', 'O*NET_Title', 
            'O*NET_RIASEC', 'ESCO_Preferred_Label'
        ])
        
        # Convert to list of JobData objects
        job_data_list = []
        for _, row in filtered_df.iterrows():
            try:
                job_data = JobData(
                    nco_2015_code=str(row['NCO_2015_Code']),
                    nco_2015_title=str(row['NCO_2015_Title']),
                    onet_title=str(row['O*NET_Title']),
                    onet_riasec=str(row['O*NET_RIASEC']),
                    esco_preferred_label=str(row['ESCO_Preferred_Label'])
                )
                job_data_list.append(job_data)
            except Exception as e:
                # Skip rows that can't be converted to JobData
                print(f"Warning: Skipping row due to error: {e}")
                continue
        
        return job_data_list
    
    def get_summary(self) -> dict:
        """
        Get summary statistics about the loaded data.
        
        Returns:
            Dictionary with summary statistics.
        """
        try:
            df = pd.read_excel(self.file_path)
            
            total_records = len(df)
            successful_records = len(df[df['NCO_Processing_Status'] == 'SUCCESS'])
            
            # Count unique values for key fields
            unique_nco_codes = df['NCO_2015_Code'].nunique() if 'NCO_2015_Code' in df.columns else 0
            unique_onet_titles = df['O*NET_Title'].nunique() if 'O*NET_Title' in df.columns else 0
            unique_esco_labels = df['ESCO_Preferred_Label'].nunique() if 'ESCO_Preferred_Label' in df.columns else 0
            
            return {
                "total_records": total_records,
                "successful_mappings": successful_records,
                "success_rate": successful_records / total_records if total_records > 0 else 0,
                "unique_nco_codes": unique_nco_codes,
                "unique_onet_titles": unique_onet_titles,
                "unique_esco_labels": unique_esco_labels,
                "file_path": str(self.file_path)
            }
        except Exception as e:
            return {"error": str(e)}


class RIASECMatcher:
    """RIASEC matching functionality for comparing user and job RIASEC codes"""
    
    def __init__(self, job_data: List[JobData]):
        """
        Initialize the RIASEC matcher with job data.
        
        Args:
            job_data: List of JobData objects to match against.
        """
        self.job_data = job_data
    
    def calculate_riasec_similarity(self, user_riasec: str, job_riasec: str) -> float:
        """
        Calculate similarity score between user RIASEC and job RIASEC codes.
        
        Args:
            user_riasec: User's RIASEC code (e.g., "IRE")
            job_riasec: Job's RIASEC code (e.g., "RIC")
            
        Returns:
            Similarity score between 0.0 and 1.0, where 1.0 means perfect match.
        """
        # Clean and normalize the RIASEC codes
        user_riasec = self._normalize_riasec(user_riasec)
        job_riasec = self._normalize_riasec(job_riasec)
        
        if not user_riasec or not job_riasec:
            return 0.0
        
        # Count matching letters
        user_letters = set(user_riasec)
        job_letters = set(job_riasec)
        
        # Calculate intersection (matching letters) and union (total unique letters)
        matching_letters = user_letters.intersection(job_letters)
        total_unique_letters = user_letters.union(job_letters)
        
        # Similarity score = matching letters / total unique letters
        if not total_unique_letters:
            return 0.0
        
        similarity = len(matching_letters) / len(total_unique_letters)
        return similarity
    
    def _normalize_riasec(self, riasec_code: str) -> str:
        """
        Normalize RIASEC code by removing spaces, converting to uppercase, and removing duplicates.
        
        Args:
            riasec_code: Raw RIASEC code string
            
        Returns:
            Normalized RIASEC code string
        """
        if not riasec_code:
            return ""
        
        # Remove spaces, convert to uppercase, and remove duplicates while preserving order
        normalized = ""
        seen = set()
        for char in riasec_code.upper().replace(" ", "").replace(",", ""):
            if char in "RIASEC" and char not in seen:
                normalized += char
                seen.add(char)
        
        return normalized
    
    def find_matching_jobs(self, user_riasec: str, top_k: int = 10) -> List[Tuple[JobData, float]]:
        """
        Find jobs that match the user's RIASEC code.
        
        Args:
            user_riasec: User's RIASEC code (e.g., "IRE")
            top_k: Number of top matching jobs to return
            
        Returns:
            List of tuples containing (JobData, similarity_score) sorted by similarity (highest first)
        """
        matches = []
        
        for job in self.job_data:
            similarity = self.calculate_riasec_similarity(user_riasec, job.onet_riasec)
            matches.append((job, similarity))
        
        # Sort by similarity score (highest first) and return top_k
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches[:top_k]
    
    def get_riasec_statistics(self) -> Dict[str, int]:
        """
        Get statistics about RIASEC codes in the job data.
        
        Returns:
            Dictionary with RIASEC code frequencies
        """
        riasec_counts = {}
        
        for job in self.job_data:
            normalized_riasec = self._normalize_riasec(job.onet_riasec)
            if normalized_riasec:
                riasec_counts[normalized_riasec] = riasec_counts.get(normalized_riasec, 0) + 1
        
        return riasec_counts


class InterestClusterMatcher:
    """Interest cluster matching functionality for filtering jobs by interest areas"""
    
    # Interest clusters defined based on PRD
    INTEREST_CLUSTERS = {
        "Art & Design": {
            "keywords": [
                "artist", "designer", "creative", "art", "design", "visual", "graphic", "illustrator",
                "animator", "photographer", "architect", "interior", "fashion", "multimedia", "digital art"
            ],
            "description": "Creative and artistic fields including visual arts, design, and multimedia"
        },
        "Business & Entrepreneurship": {
            "keywords": [
                "business", "entrepreneur", "commerce", "marketing", "advertising", "sales", "management",
                "finance", "accounting", "real estate", "event management", "consultant", "analyst",
                "strategy", "operations", "human resources", "project manager"
            ],
            "description": "Business management, entrepreneurship, and commercial activities"
        },
        "Engineering & Technical": {
            "keywords": [
                "engineer", "engineering", "technical", "aerospace", "chemical", "civil", "electrical",
                "mechanical", "software", "computer", "systems", "technical", "technology", "automation",
                "robotics", "electronics", "telecommunications", "construction"
            ],
            "description": "Engineering disciplines and technical fields"
        },
        "Healthcare & Wellness": {
            "keywords": [
                "health", "medical", "healthcare", "doctor", "nurse", "physician", "therapist", "medicine",
                "wellness", "nutrition", "dietetics", "sports medicine", "alternative medicine",
                "mental health", "psychology", "counseling", "pharmacy", "dentistry", "veterinary"
            ],
            "description": "Healthcare, medical, and wellness professions"
        },
        "Language & Literature": {
            "keywords": [
                "language", "literature", "writing", "creative writing", "teaching", "education",
                "linguistics", "translation", "interpreter", "journalism", "editor", "publisher",
                "library", "information science", "communication", "media"
            ],
            "description": "Language, literature, and communication fields"
        },
        "Science & Research": {
            "keywords": [
                "scientist", "research", "biology", "chemistry", "physics", "environmental science",
                "space science", "laboratory", "analyst", "researcher", "data scientist", "statistician",
                "geologist", "meteorologist", "biologist", "chemist", "physicist"
            ],
            "description": "Scientific research and analysis fields"
        },
        "Social & Community Service": {
            "keywords": [
                "social", "community", "service", "social work", "counseling", "human rights",
                "advocacy", "public policy", "child development", "family", "teaching", "education",
                "nonprofit", "volunteer", "community organizer", "case worker"
            ],
            "description": "Social services and community-oriented professions"
        },
        "Technology & Innovation": {
            "keywords": [
                "technology", "innovation", "cybersecurity", "programming", "coding", "software",
                "developer", "programmer", "data", "artificial intelligence", "machine learning",
                "robotics", "electronics", "telecommunications", "IT", "information technology",
                "network", "database", "web", "mobile", "cloud"
            ],
            "description": "Technology, innovation, and digital fields"
        }
    }
    
    def __init__(self, job_data: List[JobData]):
        """
        Initialize the interest cluster matcher with job data.
        
        Args:
            job_data: List of JobData objects to match against.
        """
        self.job_data = job_data
        self._build_keyword_index()
    
    def _build_keyword_index(self):
        """Build an index of jobs by keywords for faster matching"""
        self.keyword_to_jobs = {}
        for job in self.job_data:
            # Combine job title and O*NET title for better matching
            text = f"{job.nco_2015_title} {job.onet_title} {job.esco_preferred_label}".lower()
            words = re.findall(r'\b\w+\b', text)
            
            for word in words:
                if word not in self.keyword_to_jobs:
                    self.keyword_to_jobs[word] = []
                self.keyword_to_jobs[word].append(job)
    
    def get_available_clusters(self) -> List[str]:
        """
        Get list of available interest clusters.
        
        Returns:
            List of cluster names.
        """
        return list(self.INTEREST_CLUSTERS.keys())
    
    def get_cluster_keywords(self, cluster_name: str) -> List[str]:
        """
        Get keywords for a specific interest cluster.
        
        Args:
            cluster_name: Name of the interest cluster.
            
        Returns:
            List of keywords for the cluster.
        """
        if cluster_name not in self.INTEREST_CLUSTERS:
            return []
        return self.INTEREST_CLUSTERS[cluster_name]["keywords"]
    
    def calculate_cluster_match_score(self, job: JobData, cluster_name: str) -> float:
        """
        Calculate how well a job matches a specific interest cluster.
        
        Args:
            job: JobData object to evaluate.
            cluster_name: Name of the interest cluster.
            
        Returns:
            Match score between 0.0 and 1.0.
        """
        if cluster_name not in self.INTEREST_CLUSTERS:
            return 0.0
        
        keywords = self.INTEREST_CLUSTERS[cluster_name]["keywords"]
        
        # Combine job title and O*NET title for matching
        text = f"{job.nco_2015_title} {job.onet_title} {job.esco_preferred_label}".lower()
        text_words = set(re.findall(r'\b\w+\b', text))
        
        # Count matching keywords
        matching_keywords = 0
        for keyword in keywords:
            if keyword.lower() in text_words:
                matching_keywords += 1
        
        # Score = matching keywords / total keywords in cluster
        if not keywords:
            return 0.0
        
        return matching_keywords / len(keywords)
    
    def filter_jobs_by_clusters(self, selected_clusters: List[str], min_score: float = 0.1) -> List[Tuple[JobData, Dict[str, float]]]:
        """
        Filter jobs based on selected interest clusters.
        
        Args:
            selected_clusters: List of interest cluster names.
            min_score: Minimum match score to include a job.
            
        Returns:
            List of tuples containing (JobData, cluster_scores_dict) sorted by best match.
        """
        if not selected_clusters:
            return []
        
        # Validate cluster names
        valid_clusters = [cluster for cluster in selected_clusters if cluster in self.INTEREST_CLUSTERS]
        if not valid_clusters:
            return []
        
        job_matches = []
        
        for job in self.job_data:
            cluster_scores = {}
            max_score = 0.0
            
            for cluster in valid_clusters:
                score = self.calculate_cluster_match_score(job, cluster)
                cluster_scores[cluster] = score
                max_score = max(max_score, score)
            
            # Only include jobs that meet the minimum score threshold
            if max_score >= min_score:
                job_matches.append((job, cluster_scores))
        
        # Sort by the highest cluster score
        job_matches.sort(key=lambda x: max(x[1].values()), reverse=True)
        
        return job_matches
    
    def get_job_cluster_matches(self, job: JobData) -> Dict[str, float]:
        """
        Get all cluster match scores for a specific job.
        
        Args:
            job: JobData object to evaluate.
            
        Returns:
            Dictionary mapping cluster names to match scores.
        """
        cluster_scores = {}
        for cluster_name in self.INTEREST_CLUSTERS:
            score = self.calculate_cluster_match_score(job, cluster_name)
            if score > 0:
                cluster_scores[cluster_name] = score
        
        return cluster_scores
    
    def get_cluster_statistics(self) -> Dict[str, int]:
        """
        Get statistics about how many jobs match each cluster.
        
        Returns:
            Dictionary mapping cluster names to job counts.
        """
        cluster_counts = {}
        
        for cluster_name in self.INTEREST_CLUSTERS:
            count = 0
            for job in self.job_data:
                if self.calculate_cluster_match_score(job, cluster_name) > 0:
                    count += 1
            cluster_counts[cluster_name] = count
        
        return cluster_counts


# Convenience function for easy usage
def load_nco_data(file_path: Optional[str] = None) -> List[JobData]:
    """
    Convenience function to load NCO job data.
    
    Args:
        file_path: Path to the NCO_ONET.xlsx file. If None, uses default location.
        
    Returns:
        List of JobData objects with successful mappings only.
    """
    loader = NCODataLoader(file_path)
    return loader.load_data()


def create_riasec_matcher(file_path: Optional[str] = None) -> RIASECMatcher:
    """
    Convenience function to create a RIASEC matcher with loaded job data.
    
    Args:
        file_path: Path to the NCO_ONET.xlsx file. If None, uses default location.
        
    Returns:
        RIASECMatcher instance with loaded job data.
    """
    job_data = load_nco_data(file_path)
    return RIASECMatcher(job_data)


def create_interest_cluster_matcher(file_path: Optional[str] = None) -> InterestClusterMatcher:
    """
    Convenience function to create an interest cluster matcher with loaded job data.
    
    Args:
        file_path: Path to the NCO_ONET.xlsx file. If None, uses default location.
        
    Returns:
        InterestClusterMatcher instance with loaded job data.
    """
    job_data = load_nco_data(file_path)
    return InterestClusterMatcher(job_data)


if __name__ == "__main__":
    # Example usage
    loader = NCODataLoader()
    
    # Get summary
    summary = loader.get_summary()
    print("Data Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    # Load data
    print("\nLoading job data...")
    job_data = loader.load_data()
    print(f"Loaded {len(job_data)} job records")
    
    # Show first few examples
    if job_data:
        print("\nFirst 3 job records:")
        for i, job in enumerate(job_data[:3]):
            print(f"\n{i+1}. {job.nco_2015_title}")
            print(f"   NCO Code: {job.nco_2015_code}")
            print(f"   O*NET Title: {job.onet_title}")
            print(f"   RIASEC: {job.onet_riasec}")
            print(f"   ESCO Label: {job.esco_preferred_label}")
    
    # Demonstrate RIASEC matching
    print("\n" + "="*50)
    print("RIASEC MATCHING DEMONSTRATION")
    print("="*50)
    
    # Create RIASEC matcher
    matcher = create_riasec_matcher()
    
    # Show RIASEC statistics
    riasec_stats = matcher.get_riasec_statistics()
    print(f"\nRIASEC Code Statistics (top 10):")
    sorted_stats = sorted(riasec_stats.items(), key=lambda x: x[1], reverse=True)
    for riasec_code, count in sorted_stats[:10]:
        print(f"  {riasec_code}: {count} jobs")
    
    # Test RIASEC matching with example user codes
    test_user_codes = ["IRE", "RIA", "SEC", "RCE", "IAR"]
    
    for user_code in test_user_codes:
        print(f"\n--- Matching jobs for user RIASEC: {user_code} ---")
        matches = matcher.find_matching_jobs(user_code, top_k=5)
        
        if matches:
            for i, (job, similarity) in enumerate(matches, 1):
                print(f"{i}. {job.nco_2015_title}")
                print(f"   Similarity: {similarity:.3f}")
                print(f"   Job RIASEC: {job.onet_riasec}")
                print(f"   O*NET: {job.onet_title}")
        else:
            print("   No matches found")
    
    # Test similarity calculation with specific examples
    print(f"\n--- Similarity Score Examples ---")
    test_cases = [
        ("IRE", "IRE"),  # Perfect match
        ("IRE", "RIC"),  # 2/3 match
        ("IRE", "SEC"),  # 1/4 match
        ("RIA", "RIA"),  # Perfect match
        ("RIA", "RIC"),  # 2/3 match
    ]
    
    for user_riasec, job_riasec in test_cases:
        similarity = matcher.calculate_riasec_similarity(user_riasec, job_riasec)
        print(f"User: {user_riasec} vs Job: {job_riasec} = {similarity:.3f}")
    
    # Demonstrate Interest Cluster Matching
    print("\n" + "="*50)
    print("INTEREST CLUSTER MATCHING DEMONSTRATION")
    print("="*50)
    
    # Create interest cluster matcher
    cluster_matcher = create_interest_cluster_matcher()
    
    # Show available clusters
    available_clusters = cluster_matcher.get_available_clusters()
    print(f"\nAvailable Interest Clusters ({len(available_clusters)}):")
    for i, cluster in enumerate(available_clusters, 1):
        keywords = cluster_matcher.get_cluster_keywords(cluster)
        print(f"{i}. {cluster} ({len(keywords)} keywords)")
        print(f"   Keywords: {', '.join(keywords[:5])}{'...' if len(keywords) > 5 else ''}")
    
    # Show cluster statistics
    cluster_stats = cluster_matcher.get_cluster_statistics()
    print(f"\nCluster Statistics (jobs per cluster):")
    sorted_stats = sorted(cluster_stats.items(), key=lambda x: x[1], reverse=True)
    for cluster, count in sorted_stats:
        print(f"  {cluster}: {count} jobs")
    
    # Test cluster matching with example selections
    test_cluster_selections = [
        ["Technology & Innovation"],
        ["Engineering & Technical", "Technology & Innovation"],
        ["Healthcare & Wellness"],
        ["Art & Design", "Creative"],
        ["Business & Entrepreneurship", "Social & Community Service"]
    ]
    
    for i, selected_clusters in enumerate(test_cluster_selections, 1):
        print(f"\n--- Test {i}: Filtering jobs for clusters: {', '.join(selected_clusters)} ---")
        matches = cluster_matcher.filter_jobs_by_clusters(selected_clusters, min_score=0.1)
        
        if matches:
            print(f"Found {len(matches)} matching jobs (showing top 5):")
            for j, (job, cluster_scores) in enumerate(matches[:5], 1):
                best_cluster = max(cluster_scores.items(), key=lambda x: x[1])
                print(f"{j}. {job.nco_2015_title}")
                print(f"   Best match: {best_cluster[0]} (score: {best_cluster[1]:.3f})")
                print(f"   O*NET: {job.onet_title}")
                print(f"   RIASEC: {job.onet_riasec}")
        else:
            print("   No matches found")
    
    # Test individual job cluster matching
    print(f"\n--- Individual Job Cluster Analysis ---")
    sample_jobs = job_data[:3]  # First 3 jobs
    for job in sample_jobs:
        print(f"\nJob: {job.nco_2015_title}")
        cluster_matches = cluster_matcher.get_job_cluster_matches(job)
        if cluster_matches:
            sorted_matches = sorted(cluster_matches.items(), key=lambda x: x[1], reverse=True)
            print(f"   Top cluster matches:")
            for cluster, score in sorted_matches[:3]:
                print(f"     {cluster}: {score:.3f}")
        else:
            print("   No cluster matches found")
