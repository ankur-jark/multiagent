"""
Comprehensive Recommendation Engine combining Vector DB and LLM.
Provides intelligent job recommendations with semantic search, personalized reasoning, and real-time descriptions.
"""

from typing import List, Dict, Any, Optional, Tuple
import logging
import time
from pydantic import BaseModel, Field
import json
from dataclasses import dataclass
from enum import Enum

try:
    from .vector_db import JobVectorDB
    from .llm_service import LLMService, MatchingReasoning, JobDescription, RIASECExplanation
    from .data_loader import create_riasec_matcher, create_interest_cluster_matcher
    from .recommendation_service import EnhancedRecommendationService
except ImportError:
    from vector_db import JobVectorDB
    from llm_service import LLMService, MatchingReasoning, JobDescription, RIASECExplanation
    from data_loader import create_riasec_matcher, create_interest_cluster_matcher
    from recommendation_service import EnhancedRecommendationService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendationType(str, Enum):
    """Types of recommendations"""
    QUICK = "quick"
    DETAILED = "detailed"
    COMPREHENSIVE = "comprehensive"


class UserProfile(BaseModel):
    """Comprehensive user profile for recommendations"""
    riasec_code: str = Field(..., description="User's RIASEC personality code")
    interest_clusters: List[str] = Field(..., description="User's interest clusters")
    experience_level: Optional[str] = Field(None, description="Experience level (entry, mid, senior)")
    education_level: Optional[str] = Field(None, description="Education level")
    preferred_work_environment: Optional[List[str]] = Field(None, description="Work environment preferences")
    career_goals: Optional[str] = Field(None, description="Career goals and aspirations")
    location_preferences: Optional[List[str]] = Field(None, description="Location preferences")
    salary_expectations: Optional[str] = Field(None, description="Salary expectations")


class JobMatch(BaseModel):
    """Detailed job match with all analysis"""
    job_id: str = Field(..., description="Unique job identifier")
    job_title: str = Field(..., description="Job title")
    nco_code: str = Field(..., description="NCO job code")
    onet_title: str = Field(..., description="O*NET job title")
    riasec_codes: str = Field(..., description="Job RIASEC codes")
    esco_label: str = Field(..., description="ESCO job label")
    
    # Scoring
    semantic_similarity: float = Field(..., description="Vector DB semantic similarity")
    riasec_compatibility: float = Field(..., description="RIASEC personality compatibility")
    interest_alignment: float = Field(..., description="Interest cluster alignment")
    overall_match_score: float = Field(..., description="Overall match score")
    
    # LLM Analysis
    personalized_reasoning: Optional[MatchingReasoning] = Field(None, description="LLM-generated personalized reasoning")
    job_description: Optional[JobDescription] = Field(None, description="LLM-generated job description")
    career_advice: Optional[str] = Field(None, description="Personalized career advice for this job")
    
    # Additional Analysis
    skill_gaps: Optional[List[str]] = Field(None, description="Identified skill gaps")
    growth_potential: Optional[str] = Field(None, description="Career growth potential")
    fit_confidence: Optional[float] = Field(None, description="Confidence in the match")


class RecommendationEngineResponse(BaseModel):
    """Comprehensive recommendation engine response"""
    user_profile: UserProfile = Field(..., description="User profile used for recommendations")
    recommendations: List[JobMatch] = Field(..., description="Job recommendations with analysis")
    search_metadata: Dict[str, Any] = Field(..., description="Search and processing metadata")
    riasec_analysis: Optional[RIASECExplanation] = Field(None, description="RIASEC personality analysis")
    career_insights: Optional[str] = Field(None, description="Overall career insights")
    processing_time: float = Field(..., description="Total processing time in seconds")


@dataclass
class SearchConfig:
    """Configuration for search parameters"""
    top_k: int = 10
    min_similarity: float = 0.1
    include_descriptions: bool = True
    include_reasoning: bool = True
    include_career_advice: bool = True
    include_riasec_analysis: bool = True
    batch_size: int = 5


class RecommendationEngine:
    """Comprehensive recommendation engine combining Vector DB and LLM"""
    
    def __init__(self, 
                 vector_db: Optional[JobVectorDB] = None,
                 llm_service: Optional[LLMService] = None,
                 config: Optional[SearchConfig] = None):
        """
        Initialize the recommendation engine.
        
        Args:
            vector_db: JobVectorDB instance
            llm_service: LLMService instance
            config: Search configuration
        """
        self.vector_db = vector_db
        self.llm_service = llm_service
        self.config = config or SearchConfig()
        
        # Initialize matchers
        self.riasec_matcher = create_riasec_matcher()
        self.cluster_matcher = create_interest_cluster_matcher()
        
        # Initialize enhanced recommendation service
        self.enhanced_service = EnhancedRecommendationService(
            vector_db=vector_db,
            llm_service=llm_service,
            riasec_matcher=self.riasec_matcher,
            cluster_matcher=self.cluster_matcher
        )
        
        logger.info("Recommendation Engine initialized")
    
    def _create_semantic_query(self, user_profile: UserProfile) -> str:
        """
        Create semantic search query from user profile.
        
        Args:
            user_profile: User profile
            
        Returns:
            Semantic search query string
        """
        query_parts = []
        
        # Add RIASEC component
        if user_profile.riasec_code:
            query_parts.append(f"RIASEC {user_profile.riasec_code}")
        
        # Add interest clusters
        if user_profile.interest_clusters:
            clusters_text = ", ".join(user_profile.interest_clusters)
            query_parts.append(f"interests {clusters_text}")
        
        # Add experience level if provided
        if user_profile.experience_level:
            query_parts.append(f"experience {user_profile.experience_level}")
        
        # Add career goals if provided
        if user_profile.career_goals:
            query_parts.append(f"goals {user_profile.career_goals}")
        
        query = " ".join(query_parts)
        logger.info(f"Generated semantic query: {query}")
        return query
    
    def _find_semantically_similar_jobs(self, 
                                      user_profile: UserProfile,
                                      top_k: int) -> List[Dict[str, Any]]:
        """
        Find semantically similar jobs using vector database.
        
        Args:
            user_profile: User profile
            top_k: Number of jobs to retrieve
            
        Returns:
            List of similar jobs with metadata
        """
        if not self.vector_db:
            raise ValueError("Vector database not initialized")
        
        # Create semantic query
        query = self._create_semantic_query(user_profile)
        
        # Search vector database
        results = self.vector_db.search_jobs(
            query=query,
            n_results=top_k * 2  # Get more results for filtering
        )
        
        logger.info(f"Found {len(results)} semantically similar jobs")
        return results
    
    def _analyze_job_match(self, 
                          user_profile: UserProfile,
                          job_result: Dict[str, Any]) -> Dict[str, float]:
        """
        Analyze job match using multiple scoring methods.
        
        Args:
            user_profile: User profile
            job_result: Job search result
            
        Returns:
            Dictionary of match scores
        """
        metadata = job_result["metadata"]
        semantic_similarity = job_result["similarity"]
        
        # Calculate RIASEC compatibility
        riasec_compatibility = self.riasec_matcher.calculate_riasec_similarity(
            user_profile.riasec_code,
            metadata["onet_riasec"]
        )
        
        # Calculate interest alignment
        interest_alignment = 0.0
        for interest in user_profile.interest_clusters:
            try:
                from .data_loader import JobData
            except ImportError:
                from data_loader import JobData
            temp_job = JobData(
                nco_2015_code=metadata["nco_2015_code"],
                nco_2015_title=metadata["nco_2015_title"],
                onet_title=metadata["onet_title"],
                onet_riasec=metadata["onet_riasec"],
                esco_preferred_label=metadata["esco_preferred_label"]
            )
            
            score = self.cluster_matcher.calculate_cluster_match_score(temp_job, interest)
            interest_alignment = max(interest_alignment, score)
        
        # Calculate overall match score
        overall_score = (
            semantic_similarity * 0.4 +
            riasec_compatibility * 0.4 +
            interest_alignment * 0.2
        )
        
        return {
            "semantic_similarity": semantic_similarity,
            "riasec_compatibility": riasec_compatibility,
            "interest_alignment": interest_alignment,
            "overall_match_score": min(overall_score, 1.0)
        }
    
    def _generate_personalized_reasoning(self,
                                       user_profile: UserProfile,
                                       job_match: JobMatch) -> Optional[MatchingReasoning]:
        """
        Generate personalized reasoning for job match using LLM.
        
        Args:
            user_profile: User profile
            job_match: Job match data
            
        Returns:
            LLM-generated matching reasoning
        """
        if not self.llm_service or not self.config.include_reasoning:
            return None
        
        try:
            # Create enhanced context for LLM
            context = f"""
            User Profile:
            - RIASEC: {user_profile.riasec_code}
            - Interests: {', '.join(user_profile.interest_clusters)}
            - Experience: {user_profile.experience_level or 'Not specified'}
            - Education: {user_profile.education_level or 'Not specified'}
            - Career Goals: {user_profile.career_goals or 'Not specified'}
            
            Job Details:
            - Title: {job_match.job_title}
            - O*NET: {job_match.onet_title}
            - RIASEC: {job_match.riasec_codes}
            - ESCO: {job_match.esco_label}
            
            Match Scores:
            - Semantic Similarity: {job_match.semantic_similarity:.3f}
            - RIASEC Compatibility: {job_match.riasec_compatibility:.3f}
            - Interest Alignment: {job_match.interest_alignment:.3f}
            - Overall Score: {job_match.overall_match_score:.3f}
            """
            
            reasoning = self.llm_service.generate_matching_reasoning(
                user_riasec=user_profile.riasec_code,
                user_interests=user_profile.interest_clusters,
                job_title=job_match.job_title,
                job_riasec=job_match.riasec_codes,
                job_esco_label=job_match.esco_label,
                similarity_score=job_match.overall_match_score
            )
            
            return reasoning
        
        except Exception as e:
            logger.error(f"Error generating personalized reasoning: {e}")
            return None
    
    def _generate_job_description(self, job_match: JobMatch) -> Optional[JobDescription]:
        """
        Generate job description in real-time using LLM.
        
        Args:
            job_match: Job match data
            
        Returns:
            LLM-generated job description
        """
        if not self.llm_service or not self.config.include_descriptions:
            return None
        
        try:
            description = self.llm_service.generate_job_description(
                job_title=job_match.job_title,
                onet_title=job_match.onet_title,
                riasec_codes=job_match.riasec_codes,
                esco_label=job_match.esco_label,
                nco_code=job_match.nco_code
            )
            
            return description
        
        except Exception as e:
            logger.error(f"Error generating job description: {e}")
            return None
    
    def _generate_career_advice(self,
                              user_profile: UserProfile,
                              job_match: JobMatch) -> Optional[str]:
        """
        Generate personalized career advice for job match.
        
        Args:
            user_profile: User profile
            job_match: Job match data
            
        Returns:
            Personalized career advice
        """
        if not self.llm_service or not self.config.include_career_advice:
            return None
        
        try:
            # Create context for career advice
            context = f"""
            User Profile:
            - RIASEC: {user_profile.riasec_code}
            - Interests: {', '.join(user_profile.interest_clusters)}
            - Experience: {user_profile.experience_level or 'Not specified'}
            - Career Goals: {user_profile.career_goals or 'Not specified'}
            
            Recommended Job: {job_match.job_title}
            Match Score: {job_match.overall_match_score:.3f}
            """
            
            advice = self.llm_service.generate_career_advice(
                user_riasec=user_profile.riasec_code,
                user_interests=user_profile.interest_clusters,
                top_jobs=[{
                    "metadata": {
                        "nco_2015_title": job_match.job_title,
                        "onet_riasec": job_match.riasec_codes
                    },
                    "similarity": job_match.overall_match_score
                }]
            )
            
            return advice
        
        except Exception as e:
            logger.error(f"Error generating career advice: {e}")
            return None
    
    def _analyze_riasec_profile(self, user_profile: UserProfile) -> Optional[RIASECExplanation]:
        """
        Analyze user's RIASEC profile using LLM.
        
        Args:
            user_profile: User profile
            
        Returns:
            RIASEC personality analysis
        """
        if not self.llm_service or not self.config.include_riasec_analysis:
            return None
        
        try:
            explanation = self.llm_service.explain_riasec_code(user_profile.riasec_code)
            return explanation
        
        except Exception as e:
            logger.error(f"Error analyzing RIASEC profile: {e}")
            return None
    
    def get_recommendations(self, 
                          user_profile: UserProfile,
                          recommendation_type: RecommendationType = RecommendationType.DETAILED) -> RecommendationEngineResponse:
        """
        Get comprehensive job recommendations.
        
        Args:
            user_profile: User profile
            recommendation_type: Type of recommendations to generate
            
        Returns:
            Comprehensive recommendation response
        """
        start_time = time.time()
        
        logger.info(f"Generating {recommendation_type.value} recommendations for user {user_profile.riasec_code}")
        
        # Adjust configuration based on recommendation type
        if recommendation_type == RecommendationType.QUICK:
            self.config.include_descriptions = False
            self.config.include_reasoning = False
            self.config.include_career_advice = False
            self.config.include_riasec_analysis = False
        elif recommendation_type == RecommendationType.COMPREHENSIVE:
            self.config.include_descriptions = True
            self.config.include_reasoning = True
            self.config.include_career_advice = True
            self.config.include_riasec_analysis = True
        
        # Step 1: Find semantically similar jobs
        similar_jobs = self._find_semantically_similar_jobs(
            user_profile, 
            self.config.top_k
        )
        
        # Step 2: Analyze each job match
        job_matches = []
        for job_result in similar_jobs:
            # Analyze match scores
            scores = self._analyze_job_match(user_profile, job_result)
            
            # Create job match object
            metadata = job_result["metadata"]
            job_match = JobMatch(
                job_id=job_result["id"],
                job_title=metadata["nco_2015_title"],
                nco_code=metadata["nco_2015_code"],
                onet_title=metadata["onet_title"],
                riasec_codes=metadata["onet_riasec"],
                esco_label=metadata["esco_preferred_label"],
                semantic_similarity=scores["semantic_similarity"],
                riasec_compatibility=scores["riasec_compatibility"],
                interest_alignment=scores["interest_alignment"],
                overall_match_score=scores["overall_match_score"]
            )
            
            # Filter by minimum similarity
            if job_match.overall_match_score >= self.config.min_similarity:
                job_matches.append(job_match)
        
        # Sort by overall match score
        job_matches.sort(key=lambda x: x.overall_match_score, reverse=True)
        
        # Limit to requested number
        job_matches = job_matches[:self.config.top_k]
        
        # Step 3: Generate LLM analysis for each job match
        if self.llm_service:
            logger.info("Generating LLM analysis for job matches...")
            
            for i, job_match in enumerate(job_matches):
                logger.info(f"Processing job {i+1}/{len(job_matches)}: {job_match.job_title}")
                
                # Generate personalized reasoning using the new function
                if self.llm_service:
                    job_data = {
                        'job_title': job_match.job_title,
                        'onet_title': job_match.onet_title,
                        'riasec_codes': job_match.riasec_codes,
                        'esco_label': job_match.esco_label,
                        'match_score': job_match.overall_match_score,
                        'semantic_similarity': job_match.semantic_similarity,
                        'riasec_compatibility': job_match.riasec_compatibility,
                        'interest_alignment': job_match.interest_alignment
                    }
                    
                    reasoning_text = self.llm_service.generate_match_reasoning(
                        user_profile.riasec_code, job_data
                    )
                    
                    # Create MatchingReasoning object with the generated text
                    try:
                        from .llm_service import MatchingReasoning
                    except ImportError:
                        from llm_service import MatchingReasoning
                    job_match.personalized_reasoning = MatchingReasoning(
                        user_profile=f"User with {user_profile.riasec_code} personality type",
                        job_title=job_match.job_title,
                        riasec_match=f"RIASEC compatibility: {job_match.riasec_compatibility:.3f}",
                        interest_match=f"Interest alignment: {job_match.interest_alignment:.3f}",
                        overall_fit=reasoning_text,
                        strengths=["Personality compatibility", "Interest alignment"],
                        considerations=["Further research recommended"]
                    )
                
                # Generate job description using the new function
                if self.llm_service:
                    job_context = {
                        'onet_title': job_match.onet_title,
                        'riasec_codes': job_match.riasec_codes,
                        'esco_label': job_match.esco_label,
                        'nco_code': job_match.nco_code
                    }
                    
                    description_text = self.llm_service.generate_job_description(
                        job_match.job_title, job_context
                    )
                    
                    # Create JobDescription object with the generated text
                    try:
                        from .llm_service import JobDescription
                    except ImportError:
                        from llm_service import JobDescription
                    job_match.job_description = JobDescription(
                        title=job_match.job_title,
                        description=description_text,
                        day_at_work="See detailed description above",
                        income_scope="Competitive salary with growth potential",
                        challenges="See detailed description above",
                        preparation="See detailed description above",
                        min_qualification="See detailed description above",
                        training_required="See detailed description above",
                        work_experience="See detailed description above"
                    )
                
                # Generate career advice
                job_match.career_advice = self._generate_career_advice(
                    user_profile, job_match
                )
        
        # Step 4: Generate RIASEC analysis
        riasec_analysis = self._analyze_riasec_profile(user_profile)
        
        # Step 5: Generate overall career insights
        career_insights = None
        if self.llm_service and job_matches:
            try:
                career_insights = self.llm_service.generate_career_advice(
                    user_riasec=user_profile.riasec_code,
                    user_interests=user_profile.interest_clusters,
                    top_jobs=[{
                        "metadata": {
                            "nco_2015_title": match.job_title,
                            "onet_riasec": match.riasec_codes
                        },
                        "similarity": match.overall_match_score
                    } for match in job_matches[:3]]
                )
            except Exception as e:
                logger.error(f"Error generating career insights: {e}")
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Create search metadata
        search_metadata = {
            "total_jobs_found": len(similar_jobs),
            "jobs_after_filtering": len(job_matches),
            "search_query": self._create_semantic_query(user_profile),
            "recommendation_type": recommendation_type.value,
            "llm_available": self.llm_service is not None
        }
        
        # Create response
        response = RecommendationEngineResponse(
            user_profile=user_profile,
            recommendations=job_matches,
            search_metadata=search_metadata,
            riasec_analysis=riasec_analysis,
            career_insights=career_insights,
            processing_time=processing_time
        )
        
        logger.info(f"Generated {len(job_matches)} recommendations in {processing_time:.2f}s")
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
            List of quick recommendations
        """
        user_profile = UserProfile(
            riasec_code=user_riasec,
            interest_clusters=interest_clusters
        )
        
        response = self.get_recommendations(
            user_profile, 
            RecommendationType.QUICK
        )
        
        # Convert to simplified format
        quick_recs = []
        for match in response.recommendations:
            quick_recs.append({
                "job_title": match.job_title,
                "nco_code": match.nco_code,
                "riasec_codes": match.riasec_codes,
                "esco_label": match.esco_label,
                "overall_score": match.overall_match_score,
                "semantic_similarity": match.semantic_similarity,
                "riasec_compatibility": match.riasec_compatibility,
                "interest_alignment": match.interest_alignment
            })
        
        return quick_recs


def create_recommendation_engine(vector_db: Optional[JobVectorDB] = None,
                               llm_service: Optional[LLMService] = None,
                               config: Optional[SearchConfig] = None) -> RecommendationEngine:
    """
    Create a recommendation engine with all components.
    
    Args:
        vector_db: JobVectorDB instance (optional)
        llm_service: LLMService instance (optional)
        config: Search configuration (optional)
        
    Returns:
        RecommendationEngine instance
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
    
    return RecommendationEngine(
        vector_db=vector_db,
        llm_service=llm_service,
        config=config
    )


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Test recommendation engine")
    parser.add_argument("--riasec", type=str, default="IRE", help="User RIASEC code")
    parser.add_argument("--interests", nargs="+", default=["Technology & Innovation"], 
                       help="Interest clusters")
    parser.add_argument("--type", choices=["quick", "detailed", "comprehensive"], 
                       default="detailed", help="Recommendation type")
    parser.add_argument("--top-k", type=int, default=3, help="Number of recommendations")
    args = parser.parse_args()
    
    try:
        # Create recommendation engine
        engine = create_recommendation_engine()
        
        # Create user profile
        user_profile = UserProfile(
            riasec_code=args.riasec,
            interest_clusters=args.interests,
            experience_level="mid",
            career_goals="Advance in technology field"
        )
        
        # Get recommendations
        recommendation_type = RecommendationType(args.type)
        response = engine.get_recommendations(user_profile, recommendation_type)
        
        # Display results
        print(f"\n{'='*60}")
        print(f"RECOMMENDATION ENGINE RESULTS")
        print(f"{'='*60}")
        print(f"User Profile: {user_profile.riasec_code} + {', '.join(user_profile.interest_clusters)}")
        print(f"Recommendation Type: {recommendation_type.value}")
        print(f"Processing Time: {response.processing_time:.2f}s")
        print(f"Total Found: {len(response.recommendations)}")
        
        if response.riasec_analysis:
            print(f"\nRIASEC Analysis:")
            print(f"Personality Traits: {', '.join(response.riasec_analysis.personality_traits)}")
            print(f"Career Paths: {', '.join(response.riasec_analysis.career_paths)}")
        
        print(f"\nTop Recommendations:")
        for i, match in enumerate(response.recommendations, 1):
            print(f"\n{i}. {match.job_title}")
            print(f"   Overall Score: {match.overall_match_score:.3f}")
            print(f"   RIASEC: {match.riasec_codes}")
            print(f"   ESCO: {match.esco_label}")
            
            if match.personalized_reasoning:
                print(f"   Reasoning: {match.personalized_reasoning.overall_fit}")
            
            if match.job_description:
                print(f"   Description: {match.job_description.description[:100]}...")
            
            if match.career_advice:
                print(f"   Career Advice: {match.career_advice[:100]}...")
        
        if response.career_insights:
            print(f"\nCareer Insights:")
            print(f"{response.career_insights[:200]}...")
        
        print(f"\nRecommendation engine test completed successfully!")
    
    except Exception as e:
        print(f"Error testing recommendation engine: {e}")
        import traceback
        traceback.print_exc()
