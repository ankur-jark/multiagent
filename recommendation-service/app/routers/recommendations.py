"""
FastAPI router for job recommendations.
Provides REST API endpoints for the recommendation engine.
"""

from fastapi import APIRouter, HTTPException, Depends
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import logging
import time

try:
    from ..recommendation_engine import create_recommendation_engine, UserProfile, RecommendationType
    from ..llm_service import LLMService
    from ..vector_db import JobVectorDB
except ImportError:
    from recommendation_engine import create_recommendation_engine, UserProfile, RecommendationType
    from llm_service import LLMService
    from vector_db import JobVectorDB

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/recommendations", tags=["recommendations"])


# Request/Response Models
class UserProfileRequest(BaseModel):
    """User profile request model"""
    riasec_code: str = Field(..., description="User's RIASEC personality code", min_length=1, max_length=6)
    interest_clusters: List[str] = Field(..., description="User's interest clusters", min_items=1)
    experience_level: Optional[str] = Field(None, description="Experience level (entry, mid, senior)")
    education_level: Optional[str] = Field(None, description="Education level")
    career_goals: Optional[str] = Field(None, description="Career goals and aspirations")
    location_preferences: Optional[List[str]] = Field(None, description="Location preferences")
    salary_expectations: Optional[str] = Field(None, description="Salary expectations")


class JobRecommendationResponse(BaseModel):
    """Individual job recommendation response model"""
    job_title: str = Field(..., description="Job title")
    nco_code: str = Field(..., description="NCO job code")
    onet_title: str = Field(..., description="O*NET job title")
    match_score: float = Field(..., description="Overall match score (0.0 to 1.0)")
    semantic_similarity: float = Field(..., description="Semantic similarity score")
    riasec_compatibility: float = Field(..., description="RIASEC compatibility score")
    interest_alignment: float = Field(..., description="Interest alignment score")
    riasec_match: str = Field(..., description="Job's RIASEC codes")
    esco_label: str = Field(..., description="ESCO job label")
    llm_reasoning: Optional[str] = Field(None, description="LLM-generated matching reasoning")
    job_description: Optional[str] = Field(None, description="LLM-generated job description")
    career_advice: Optional[str] = Field(None, description="Personalized career advice")
    skills: Optional[List[str]] = Field(None, description="Required skills")
    growth_potential: Optional[str] = Field(None, description="Career growth potential")


class UserProfileResponse(BaseModel):
    """User profile response model"""
    riasec_code: str = Field(..., description="User's RIASEC code")
    interest_clusters: List[str] = Field(..., description="User's interest clusters")
    total_interests: int = Field(..., description="Total number of interest clusters")


class RecommendResponse(BaseModel):
    """Main recommendation response model"""
    user_profile: UserProfileResponse = Field(..., description="User profile summary")
    recommendations: List[JobRecommendationResponse] = Field(..., description="Job recommendations")
    total_found: int = Field(..., description="Total number of recommendations")
    processing_time: float = Field(..., description="Processing time in seconds")
    search_query: Optional[str] = Field(None, description="Generated search query")
    recommendation_type: str = Field(..., description="Type of recommendations generated")


class RecommendRequest(BaseModel):
    """Recommendation request model"""
    user_profile: UserProfileRequest = Field(..., description="User profile")
    top_k: int = Field(default=10, description="Number of recommendations to return", ge=1, le=50)
    include_reasoning: bool = Field(default=True, description="Include LLM-generated reasoning")
    include_descriptions: bool = Field(default=True, description="Include job descriptions")
    include_career_advice: bool = Field(default=False, description="Include career advice")
    min_similarity: float = Field(default=0.1, description="Minimum similarity threshold", ge=0.0, le=1.0)
    recommendation_type: str = Field(default="detailed", description="Type of recommendations (quick, detailed, comprehensive)")


# Dependency injection
def get_recommendation_engine() -> Any:
    """Get recommendation engine instance"""
    try:
        return create_recommendation_engine()
    except Exception as e:
        logger.error(f"Failed to create recommendation engine: {e}")
        raise HTTPException(status_code=500, detail="Recommendation service unavailable")


# API Endpoints
@router.post("/recommend", response_model=RecommendResponse)
async def get_recommendations(
    request: RecommendRequest,
    engine: Any = Depends(get_recommendation_engine)
) -> RecommendResponse:
    """
    Get job recommendations based on user profile.
    
    Args:
        request: Recommendation request with user profile and preferences
        engine: Recommendation engine instance
        
    Returns:
        Job recommendations with match scores and LLM-generated content
    """
    start_time = time.time()
    
    try:
        logger.info(f"Received recommendation request for RIASEC: {request.user_profile.riasec_code}")
        
        # Convert request to internal user profile
        user_profile = UserProfile(
            riasec_code=request.user_profile.riasec_code,
            interest_clusters=request.user_profile.interest_clusters,
            experience_level=request.user_profile.experience_level,
            education_level=request.user_profile.education_level,
            career_goals=request.user_profile.career_goals,
            location_preferences=request.user_profile.location_preferences,
            salary_expectations=request.user_profile.salary_expectations
        )
        
        # Determine recommendation type
        recommendation_type = RecommendationType(request.recommendation_type)
        
        # Get recommendations from engine
        response = engine.get_recommendations(user_profile, recommendation_type)
        
        # Convert to API response format
        api_recommendations = []
        for match in response.recommendations[:request.top_k]:
            # Extract skills from job description if available
            skills = []
            if match.job_description and match.job_description.training_required:
                # Simple skill extraction (could be enhanced with NLP)
                skills_text = match.job_description.training_required.lower()
                common_skills = ["python", "java", "javascript", "sql", "machine learning", "data analysis", 
                               "project management", "communication", "leadership", "problem solving"]
                for skill in common_skills:
                    if skill in skills_text:
                        skills.append(skill.title())
            
            # Create API recommendation
            api_rec = JobRecommendationResponse(
                job_title=match.job_title,
                nco_code=match.nco_code,
                onet_title=match.onet_title,
                match_score=match.overall_match_score,
                semantic_similarity=match.semantic_similarity,
                riasec_compatibility=match.riasec_compatibility,
                interest_alignment=match.interest_alignment,
                riasec_match=match.riasec_codes,
                esco_label=match.esco_label,
                llm_reasoning=match.personalized_reasoning.overall_fit if match.personalized_reasoning else None,
                job_description=match.job_description.description if match.job_description else None,
                career_advice=match.career_advice if request.include_career_advice else None,
                skills=skills if skills else None,
                growth_potential="High" if match.overall_match_score > 0.7 else "Medium" if match.overall_match_score > 0.4 else "Low"
            )
            api_recommendations.append(api_rec)
        
        # Create user profile response
        user_profile_response = UserProfileResponse(
            riasec_code=user_profile.riasec_code,
            interest_clusters=user_profile.interest_clusters,
            total_interests=len(user_profile.interest_clusters)
        )
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Create final response
        api_response = RecommendResponse(
            user_profile=user_profile_response,
            recommendations=api_recommendations,
            total_found=len(api_recommendations),
            processing_time=processing_time,
            search_query=response.search_metadata.get("search_query"),
            recommendation_type=recommendation_type.value
        )
        
        logger.info(f"Generated {len(api_recommendations)} recommendations in {processing_time:.2f}s")
        return api_response
    
    except ValueError as e:
        logger.error(f"Invalid request parameters: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        logger.error(f"Error generating recommendations: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/health")
async def health_check() -> Dict[str, Any]:
    """
    Health check endpoint.
    
    Returns:
        Service health status
    """
    try:
        # Test recommendation engine
        engine = create_recommendation_engine()
        
        return {
            "status": "healthy",
            "service": "recommendation-engine",
            "timestamp": time.time(),
            "components": {
                "vector_db": "available",
                "llm_service": "available" if engine.llm_service else "unavailable",
                "riasec_matcher": "available",
                "cluster_matcher": "available"
            }
        }
    
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "service": "recommendation-engine",
            "timestamp": time.time(),
            "error": str(e)
        }


@router.get("/clusters")
async def get_interest_clusters() -> Dict[str, Any]:
    """
    Get available interest clusters.
    
    Returns:
        List of available interest clusters
    """
    try:
        try:
            from .data_loader import InterestClusterMatcher
        except ImportError:
            from data_loader import InterestClusterMatcher
        
        # Create temporary matcher to get clusters
        matcher = InterestClusterMatcher([])
        clusters = matcher.get_available_clusters()
        
        return {
            "interest_clusters": clusters,
            "total_clusters": len(clusters)
        }
    
    except Exception as e:
        logger.error(f"Error getting interest clusters: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve interest clusters")


@router.get("/riasec/{code}")
async def get_riasec_explanation(code: str) -> Dict[str, Any]:
    """
    Get RIASEC code explanation.
    
    Args:
        code: RIASEC personality code
        
    Returns:
        RIASEC code explanation
    """
    try:
        # Validate RIASEC code
        if not code or len(code) > 6:
            raise HTTPException(status_code=400, detail="Invalid RIASEC code")
        
        # Get explanation from LLM service
        engine = create_recommendation_engine()
        if engine.llm_service:
            explanation = engine.llm_service.explain_riasec_code(code)
            return {
                "riasec_code": explanation.riasec_code,
                "personality_traits": explanation.personality_traits,
                "work_preferences": explanation.work_preferences,
                "career_paths": explanation.career_paths,
                "strengths": explanation.strengths,
                "development_areas": explanation.development_areas
            }
        else:
            # Fallback explanation
            return {
                "riasec_code": code,
                "personality_traits": ["Analytical", "Practical", "Goal-oriented"],
                "work_preferences": ["Structured environment", "Clear objectives"],
                "career_paths": ["Technical roles", "Professional services"],
                "strengths": ["Problem-solving", "Attention to detail"],
                "development_areas": ["Communication skills", "Leadership development"]
            }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting RIASEC explanation: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve RIASEC explanation")


@router.post("/quick")
async def get_quick_recommendations(
    user_profile: UserProfileRequest,
    top_k: int = 5
) -> Dict[str, Any]:
    """
    Get quick recommendations without LLM processing.
    
    Args:
        user_profile: User profile
        top_k: Number of recommendations
        
    Returns:
        Quick recommendations
    """
    try:
        engine = create_recommendation_engine()
        
        # Get quick recommendations
        recs = engine.get_quick_recommendations(
            user_riasec=user_profile.riasec_code,
            interest_clusters=user_profile.interest_clusters,
            top_k=top_k
        )
        
        return {
            "user_profile": {
                "riasec_code": user_profile.riasec_code,
                "interest_clusters": user_profile.interest_clusters
            },
            "recommendations": recs,
            "total_found": len(recs),
            "type": "quick"
        }
    
    except Exception as e:
        logger.error(f"Error getting quick recommendations: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate quick recommendations")
