"""
Enhanced Recommendation Service combining Vector DB search with LLM reasoning.
Provides intelligent job recommendations with detailed explanations.
"""

from typing import List, Dict, Any, Optional, Tuple
import logging
from pydantic import BaseModel, Field
import json

try:
    from .vector_db import JobVectorDB
    from .llm_service import LLMService, MatchingReasoning, JobDescription
    from .data_loader import create_riasec_matcher, create_interest_cluster_matcher
except ImportError:
    from vector_db import JobVectorDB
    from llm_service import LLMService, MatchingReasoning, JobDescription
    from data_loader import create_riasec_matcher, create_interest_cluster_matcher

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class JobRecommendation(BaseModel):
    """Model for job recommendation with LLM-generated reasoning"""
    job_id: str = Field(..., description="Unique job identifier")
    job_title: str = Field(..., description="Job title")
    nco_code: str = Field(..., description="NCO job code")
    onet_title: str = Field(..., description="O*NET job title")
    riasec_codes: str = Field(..., description="Job RIASEC codes")
    esco_label: str = Field(..., description="ESCO job label")
    similarity_score: float = Field(..., description="Vector similarity score")
    riasec_match_score: float = Field(..., description="RIASEC matching score")
    interest_match_score: float = Field(..., description="Interest cluster match score")
    overall_score: float = Field(..., description="Combined overall score")
    matching_reasoning: Optional[MatchingReasoning] = Field(None, description="LLM-generated matching reasoning")
    job_description: Optional[JobDescription] = Field(None, description="LLM-generated job description")


class RecommendationRequest(BaseModel):
    """Model for recommendation request"""
    user_riasec: str = Field(..., description="User's RIASEC code")
    interest_clusters: List[str] = Field(..., description="User's interest clusters")
    top_k: int = Field(default=10, description="Number of recommendations to return")
    include_descriptions: bool = Field(default=True, description="Include job descriptions")
    include_reasoning: bool = Field(default=True, description="Include matching reasoning")
    min_similarity: float = Field(default=0.1, description="Minimum similarity threshold")


class RecommendationResponse(BaseModel):
    """Model for recommendation response"""
    user_profile: Dict[str, Any] = Field(..., description="User profile summary")
    recommendations: List[JobRecommendation] = Field(..., description="Job recommendations")
    total_found: int = Field(..., description="Total number of jobs found")
    search_query: str = Field(..., description="Generated search query")
    processing_time: float = Field(..., description="Processing time in seconds")


class EnhancedRecommendationService:
    """Enhanced recommendation service combining vector DB and LLM"""
    
    def __init__(self, 
                 vector_db: Optional[JobVectorDB] = None,
                 llm_service: Optional[LLMService] = None,
                 riasec_matcher=None,
                 cluster_matcher=None):
        """
        Initialize the enhanced recommendation service.
        
        Args:
            vector_db: JobVectorDB instance
            llm_service: LLMService instance
            riasec_matcher: RIASEC matcher instance
            cluster_matcher: Interest cluster matcher instance
        """
        self.vector_db = vector_db
        self.llm_service = llm_service
        self.riasec_matcher = riasec_matcher
        self.cluster_matcher = cluster_matcher
        
        logger.info("Enhanced Recommendation Service initialized")
    
    def _create_embedding_query(self, user_riasec: str, interest_clusters: List[str]) -> str:
        """
        Convert user RIASEC and interest clusters to embedding query.
        
        Args:
            user_riasec: User's RIASEC code
            interest_clusters: User's interest clusters
            
        Returns:
            Formatted query string for embedding search
        """
        # Create a comprehensive query that captures both RIASEC and interests
        query_parts = []
        
        # Add RIASEC component
        if user_riasec:
            query_parts.append(f"RIASEC {user_riasec}")
        
        # Add interest clusters component
        if interest_clusters:
            clusters_text = ", ".join(interest_clusters)
            query_parts.append(f"interests {clusters_text}")
        
        # Combine parts
        query = " ".join(query_parts)
        
        logger.info(f"Generated embedding query: {query}")
        return query
    
    def _calculate_riasec_match_score(self, user_riasec: str, job_riasec: str) -> float:
        """
        Calculate RIASEC matching score between user and job.
        
        Args:
            user_riasec: User's RIASEC code
            job_riasec: Job's RIASEC code
            
        Returns:
            RIASEC match score (0.0 to 1.0)
        """
        if not self.riasec_matcher:
            # Fallback calculation if no matcher available
            user_letters = set(user_riasec.upper())
            job_letters = set(job_riasec.upper())
            matching = user_letters.intersection(job_letters)
            total = user_letters.union(job_letters)
            return len(matching) / len(total) if total else 0.0
        
        return self.riasec_matcher.calculate_riasec_similarity(user_riasec, job_riasec)
    
    def _calculate_interest_match_score(self, user_interests: List[str], job_title: str, job_esco: str) -> float:
        """
        Calculate interest cluster matching score.
        
        Args:
            user_interests: User's interest clusters
            job_title: Job title
            job_esco: Job ESCO label
            
        Returns:
            Interest match score (0.0 to 1.0)
        """
        if not self.cluster_matcher:
            return 0.0
        
        # Calculate match score for each interest cluster
        max_score = 0.0
        for interest in user_interests:
            # Create a temporary job data object for matching
            try:
                from .data_loader import JobData
            except ImportError:
                from data_loader import JobData
            temp_job = JobData(
                nco_2015_code="temp",
                nco_2015_title=job_title,
                onet_title=job_title,
                onet_riasec="",
                esco_preferred_label=job_esco
            )
            
            score = self.cluster_matcher.calculate_cluster_match_score(temp_job, interest)
            max_score = max(max_score, score)
        
        return max_score
    
    def _calculate_overall_score(self, 
                               similarity_score: float,
                               riasec_score: float,
                               interest_score: float,
                               weights: Dict[str, float] = None) -> float:
        """
        Calculate overall recommendation score.
        
        Args:
            similarity_score: Vector similarity score
            riasec_score: RIASEC matching score
            interest_score: Interest cluster matching score
            weights: Weights for different components
            
        Returns:
            Overall score (0.0 to 1.0)
        """
        if weights is None:
            weights = {
                "similarity": 0.4,
                "riasec": 0.4,
                "interest": 0.2
            }
        
        overall_score = (
            similarity_score * weights["similarity"] +
            riasec_score * weights["riasec"] +
            interest_score * weights["interest"]
        )
        
        return min(overall_score, 1.0)  # Cap at 1.0
    
    def get_recommendations(self, request: RecommendationRequest) -> RecommendationResponse:
        """
        Get job recommendations with LLM-generated reasoning.
        
        Args:
            request: RecommendationRequest with user profile and preferences
            
        Returns:
            RecommendationResponse with detailed recommendations
        """
        import time
        start_time = time.time()
        
        logger.info(f"Getting recommendations for user RIASEC: {request.user_riasec}, "
                   f"interests: {request.interest_clusters}")
        
        # Create embedding query
        search_query = self._create_embedding_query(request.user_riasec, request.interest_clusters)
        
        # Search vector database
        if not self.vector_db:
            raise ValueError("Vector database not initialized")
        
        vector_results = self.vector_db.search_jobs(
            query=search_query,
            n_results=request.top_k * 2  # Get more results for filtering
        )
        
        logger.info(f"Found {len(vector_results)} vector search results")
        
        # Process and score results
        recommendations = []
        for result in vector_results:
            # Extract job metadata
            metadata = result["metadata"]
            similarity_score = result["similarity"]
            
            # Calculate additional scores
            riasec_score = self._calculate_riasec_match_score(
                request.user_riasec, 
                metadata["onet_riasec"]
            )
            
            interest_score = self._calculate_interest_match_score(
                request.interest_clusters,
                metadata["nco_2015_title"],
                metadata["esco_preferred_label"]
            )
            
            # Calculate overall score
            overall_score = self._calculate_overall_score(
                similarity_score, riasec_score, interest_score
            )
            
            # Filter by minimum similarity
            if overall_score < request.min_similarity:
                continue
            
            # Create job recommendation
            job_rec = JobRecommendation(
                job_id=result["id"],
                job_title=metadata["nco_2015_title"],
                nco_code=metadata["nco_2015_code"],
                onet_title=metadata["onet_title"],
                riasec_codes=metadata["onet_riasec"],
                esco_label=metadata["esco_preferred_label"],
                similarity_score=similarity_score,
                riasec_match_score=riasec_score,
                interest_match_score=interest_score,
                overall_score=overall_score
            )
            
            recommendations.append(job_rec)
        
        # Sort by overall score
        recommendations.sort(key=lambda x: x.overall_score, reverse=True)
        
        # Limit to requested number
        recommendations = recommendations[:request.top_k]
        
        # Generate LLM reasoning and descriptions if requested
        if self.llm_service and (request.include_reasoning or request.include_descriptions):
            logger.info("Generating LLM reasoning and descriptions...")
            
            for i, rec in enumerate(recommendations):
                try:
                    # Generate matching reasoning
                    if request.include_reasoning:
                        reasoning = self.llm_service.generate_matching_reasoning(
                            user_riasec=request.user_riasec,
                            user_interests=request.interest_clusters,
                            job_title=rec.job_title,
                            job_riasec=rec.riasec_codes,
                            job_esco_label=rec.esco_label,
                            similarity_score=rec.overall_score
                        )
                        rec.matching_reasoning = reasoning
                    
                    # Generate job description
                    if request.include_descriptions:
                        description = self.llm_service.generate_job_description(
                            job_title=rec.job_title,
                            onet_title=rec.onet_title,
                            riasec_codes=rec.riasec_codes,
                            esco_label=rec.esco_label,
                            nco_code=rec.nco_code
                        )
                        rec.job_description = description
                
                except Exception as e:
                    logger.error(f"Error generating LLM content for {rec.job_title}: {e}")
                    # Continue with other recommendations
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Create user profile summary
        user_profile = {
            "riasec_code": request.user_riasec,
            "interest_clusters": request.interest_clusters,
            "total_interests": len(request.interest_clusters)
        }
        
        # Create response
        response = RecommendationResponse(
            user_profile=user_profile,
            recommendations=recommendations,
            total_found=len(recommendations),
            search_query=search_query,
            processing_time=processing_time
        )
        
        logger.info(f"Generated {len(recommendations)} recommendations in {processing_time:.2f}s")
        return response
    
    def get_quick_recommendations(self, 
                                user_riasec: str,
                                interest_clusters: List[str],
                                top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Get quick recommendations without LLM processing.
        
        Args:
            user_riasec: User's RIASEC code
            interest_clusters: User's interest clusters
            top_k: Number of recommendations
            
        Returns:
            List of job recommendations (simplified format)
        """
        request = RecommendationRequest(
            user_riasec=user_riasec,
            interest_clusters=interest_clusters,
            top_k=top_k,
            include_descriptions=False,
            include_reasoning=False
        )
        
        response = self.get_recommendations(request)
        
        # Convert to simplified format
        simplified_recs = []
        for rec in response.recommendations:
            simplified_recs.append({
                "job_title": rec.job_title,
                "nco_code": rec.nco_code,
                "riasec_codes": rec.riasec_codes,
                "esco_label": rec.esco_label,
                "overall_score": rec.overall_score,
                "similarity_score": rec.similarity_score,
                "riasec_match_score": rec.riasec_match_score,
                "interest_match_score": rec.interest_match_score
            })
        
        return simplified_recs
    
    def semantic_job_search(self, user_profile: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Perform semantic job search using vector database and RIASEC filtering.
        
        Args:
            user_profile: Dictionary containing user profile information
                - riasec_code: User's RIASEC personality code
                - interest_clusters: List of user's interest clusters
                - experience_level: Optional experience level
                - career_goals: Optional career goals
                
        Returns:
            List of job matches with scores, ranked by combined similarity
        """
        logger.info(f"Performing semantic job search for user profile: {user_profile.get('riasec_code', 'Unknown')}")
        
        # Extract user profile information
        user_riasec = user_profile.get('riasec_code', '')
        interest_clusters = user_profile.get('interest_clusters', [])
        experience_level = user_profile.get('experience_level', '')
        career_goals = user_profile.get('career_goals', '')
        
        # Step 1: Convert user profile to semantic query
        semantic_query = self._create_embedding_query(user_riasec, interest_clusters)
        logger.info(f"Generated semantic query: {semantic_query}")
        
        # Step 2: Search vector database using cosine similarity
        vector_results = self.vector_db.search_jobs(
            query=semantic_query,
            n_results=50  # Get more results for filtering
        )
        
        logger.info(f"Found {len(vector_results)} vector search results")
        
        # Step 3: Filter and rank by RIASEC code overlap and combined scores
        ranked_matches = []
        
        for result in vector_results:
            metadata = result.get('metadata', {})
            similarity_score = result.get('similarity', 0.0)
            
            # Extract job information
            job_riasec = metadata.get('onet_riasec', '')
            job_title = metadata.get('nco_2015_title', 'Unknown Job')
            onet_title = metadata.get('onet_title', '')
            esco_label = metadata.get('esco_preferred_label', '')
            nco_code = metadata.get('nco_2015_code', '')
            
            # Step 4: Calculate RIASEC code overlap
            riasec_compatibility = self.riasec_matcher.calculate_riasec_similarity(
                user_riasec, job_riasec
            )
            
            # Step 5: Calculate interest cluster alignment
            interest_alignment = 0.0
            if interest_clusters:
                try:
                    from .data_loader import JobData
                except ImportError:
                    from data_loader import JobData
                
                temp_job = JobData(
                    nco_2015_code=nco_code,
                    nco_2015_title=job_title,
                    onet_title=onet_title,
                    onet_riasec=job_riasec,
                    esco_preferred_label=esco_label
                )
                
                cluster_matches = self.cluster_matcher.get_job_cluster_matches(temp_job)
                matching_clusters = [cluster for cluster in interest_clusters if cluster in cluster_matches]
                interest_alignment = len(matching_clusters) / len(interest_clusters) if interest_clusters else 0.0
            
            # Step 6: Calculate combined similarity score
            # Weight: 40% semantic similarity, 35% RIASEC compatibility, 25% interest alignment
            combined_score = (
                0.40 * similarity_score +
                0.35 * riasec_compatibility +
                0.25 * interest_alignment
            )
            
            # Create job match result
            job_match = {
                'job_title': job_title,
                'nco_code': nco_code,
                'onet_title': onet_title,
                'riasec_codes': job_riasec,
                'esco_label': esco_label,
                'semantic_similarity': similarity_score,
                'riasec_compatibility': riasec_compatibility,
                'interest_alignment': interest_alignment,
                'combined_score': combined_score,
                'metadata': metadata
            }
            
            ranked_matches.append(job_match)
        
        # Step 7: Sort by combined score (descending)
        ranked_matches.sort(key=lambda x: x['combined_score'], reverse=True)
        
        logger.info(f"Ranked {len(ranked_matches)} job matches by combined similarity score")
        
        # Log top matches for debugging
        if ranked_matches:
            logger.info("Top 5 matches:")
            for i, match in enumerate(ranked_matches[:5]):
                logger.info(f"{i+1}. {match['job_title']} - Score: {match['combined_score']:.3f} "
                          f"(Semantic: {match['semantic_similarity']:.3f}, "
                          f"RIASEC: {match['riasec_compatibility']:.3f}, "
                          f"Interest: {match['interest_alignment']:.3f})")
        
        return ranked_matches
    
    def get_detailed_recommendations(self,
                                   user_riasec: str,
                                   interest_clusters: List[str],
                                   top_k: int = 5) -> RecommendationResponse:
        """
        Get detailed recommendations with LLM reasoning and descriptions.
        
        Args:
            user_riasec: User's RIASEC code
            interest_clusters: User's interest clusters
            top_k: Number of recommendations
            
        Returns:
            Detailed RecommendationResponse with LLM content
        """
        request = RecommendationRequest(
            user_riasec=user_riasec,
            interest_clusters=interest_clusters,
            top_k=top_k,
            include_descriptions=True,
            include_reasoning=True
        )
        
        return self.get_recommendations(request)


def create_recommendation_service(vector_db: Optional[JobVectorDB] = None,
                                llm_service: Optional[LLMService] = None) -> EnhancedRecommendationService:
    """
    Create an enhanced recommendation service with all components.
    
    Args:
        vector_db: JobVectorDB instance (optional)
        llm_service: LLMService instance (optional)
        
    Returns:
        EnhancedRecommendationService instance
    """
    # Initialize components if not provided
    if not vector_db:
        try:
            from .vector_db import JobVectorDB
        except ImportError:
            from vector_db import JobVectorDB
        vector_db = JobVectorDB()
    
    if not llm_service:
        try:
            from .llm_service import create_llm_service
        except ImportError:
            from llm_service import create_llm_service
        try:
            llm_service = create_llm_service()
        except ValueError:
            logger.warning("LLM service not available (no API key)")
            llm_service = None
    
    # Initialize matchers
    riasec_matcher = create_riasec_matcher()
    cluster_matcher = create_interest_cluster_matcher()
    
    return EnhancedRecommendationService(
        vector_db=vector_db,
        llm_service=llm_service,
        riasec_matcher=riasec_matcher,
        cluster_matcher=cluster_matcher
    )


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Test enhanced recommendation service")
    parser.add_argument("--riasec", type=str, default="IRE", help="User RIASEC code")
    parser.add_argument("--interests", nargs="+", default=["Technology & Innovation"], 
                       help="Interest clusters")
    parser.add_argument("--top-k", type=int, default=3, help="Number of recommendations")
    parser.add_argument("--quick", action="store_true", help="Use quick recommendations")
    parser.add_argument("--semantic", action="store_true", help="Test semantic search function")
    args = parser.parse_args()
    
    try:
        if args.semantic:
            # Test semantic search function
            test_semantic_search()
        else:
            # Create recommendation service
            service = create_recommendation_service()
            
            if args.quick:
                # Test quick recommendations
                print("Testing quick recommendations...")
                recs = service.get_quick_recommendations(
                    user_riasec=args.riasec,
                    interest_clusters=args.interests,
                    top_k=args.top_k
                )
                
                print(f"\nFound {len(recs)} quick recommendations:")
                for i, rec in enumerate(recs, 1):
                    print(f"\n{i}. {rec['job_title']}")
                    print(f"   Overall Score: {rec['overall_score']:.3f}")
                    print(f"   RIASEC: {rec['riasec_codes']}")
                    print(f"   ESCO: {rec['esco_label']}")
            
            else:
                # Test detailed recommendations
                print("Testing detailed recommendations...")
                response = service.get_detailed_recommendations(
                    user_riasec=args.riasec,
                    interest_clusters=args.interests,
                    top_k=args.top_k
                )
                
                print(f"\nUser Profile: {response.user_profile}")
                print(f"Search Query: {response.search_query}")
                print(f"Processing Time: {response.processing_time:.2f}s")
                print(f"Total Found: {response.total_found}")
                
                print(f"\nTop {len(response.recommendations)} Recommendations:")
                for i, rec in enumerate(response.recommendations, 1):
                    print(f"\n{i}. {rec.job_title}")
                    print(f"   Overall Score: {rec.overall_score:.3f}")
                    print(f"   RIASEC: {rec.riasec_codes}")
                    print(f"   ESCO: {rec.esco_label}")
                    
                    if rec.matching_reasoning:
                        print(f"   Reasoning: {rec.matching_reasoning.overall_fit}")
                    
                    if rec.job_description:
                        print(f"   Description: {rec.job_description.description[:100]}...")
            
            print("\nEnhanced recommendation service test completed successfully!")
    
    except Exception as e:
        print(f"Error testing recommendation service: {e}")
        import traceback
        traceback.print_exc()


def test_semantic_search():
    """Test the semantic job search function"""
    try:
        print("Testing semantic job search function...")
        
        # Create recommendation service
        service = create_recommendation_service()
        
        # Test user profiles
        test_profiles = [
            {
                "riasec_code": "IRE",
                "interest_clusters": ["Technology & Innovation"],
                "experience_level": "mid",
                "career_goals": "Advance in technology field"
            },
            {
                "riasec_code": "RIA",
                "interest_clusters": ["Art & Design", "Engineering & Technical"],
                "experience_level": "senior",
                "career_goals": "Lead creative engineering projects"
            },
            {
                "riasec_code": "SEC",
                "interest_clusters": ["Education & Training", "Healthcare & Wellness"],
                "experience_level": "entry",
                "career_goals": "Help others and make a difference"
            }
        ]
        
        for i, profile in enumerate(test_profiles, 1):
            print(f"\n=== Test {i}: {profile['riasec_code']} + {profile['interest_clusters']} ===")
            
            # Perform semantic search
            matches = service.semantic_job_search(profile)
            
            print(f"Found {len(matches)} job matches")
            
            # Show top 3 matches
            for j, match in enumerate(matches[:3], 1):
                print(f"{j}. {match['job_title']}")
                print(f"   Combined Score: {match['combined_score']:.3f}")
                print(f"   Semantic: {match['semantic_similarity']:.3f}, "
                      f"RIASEC: {match['riasec_compatibility']:.3f}, "
                      f"Interest: {match['interest_alignment']:.3f}")
                print(f"   RIASEC Codes: {match['riasec_codes']}")
                print()
        
        print("✓ Semantic job search test completed successfully!")
        
    except Exception as e:
        print(f"✗ Error testing semantic job search: {e}")
        import traceback
        traceback.print_exc()


