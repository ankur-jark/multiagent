"""
FastAPI main application for the comprehensive job recommendation service.
Integrates Chroma vector DB, LLM service, and enhanced API endpoints.
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import logging
import time
import os
from contextlib import asynccontextmanager

# Import all services
try:
    from .routers import recommendations
    from .vector_db import setup_vector_database, JobVectorDB
    from .llm_service import create_llm_service, LLMService
    from .recommendation_service import create_recommendation_service, EnhancedRecommendationService
    from .recommendation_engine import create_recommendation_engine, RecommendationEngine
    from .data_loader import load_nco_data, create_riasec_matcher, create_interest_cluster_matcher
except ImportError:
    from routers import recommendations
    from vector_db import setup_vector_database, JobVectorDB
    from llm_service import create_llm_service, LLMService
    from recommendation_service import create_recommendation_service, EnhancedRecommendationService
    from recommendation_engine import create_recommendation_engine, RecommendationEngine
    from data_loader import load_nco_data, create_riasec_matcher, create_interest_cluster_matcher

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global service instances
vector_db: Optional[JobVectorDB] = None
llm_service: Optional[LLMService] = None
recommendation_engine: Optional[RecommendationEngine] = None
data_loaded: bool = False

# Request/Response Models
class UserProfileRequest(BaseModel):
    """Enhanced user profile request model"""
    riasec_code: str = Field(..., description="User's RIASEC personality code", min_length=1, max_length=6)
    interest_clusters: List[str] = Field(..., description="User's interest clusters", min_items=1)
    experience_level: Optional[str] = Field(None, description="Experience level (entry, mid, senior)")
    education_level: Optional[str] = Field(None, description="Education level")
    career_goals: Optional[str] = Field(None, description="Career goals and aspirations")
    location_preferences: Optional[List[str]] = Field(None, description="Location preferences")
    salary_expectations: Optional[str] = Field(None, description="Salary expectations")

class JobRecommendationResponse(BaseModel):
    """Enhanced job recommendation response model"""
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

class ComprehensiveRecommendationResponse(BaseModel):
    """Comprehensive recommendation response model"""
    user_profile: Dict[str, Any] = Field(..., description="User profile summary")
    recommendations: List[JobRecommendationResponse] = Field(..., description="Job recommendations")
    total_found: int = Field(..., description="Total number of recommendations")
    processing_time: float = Field(..., description="Processing time in seconds")
    search_query: Optional[str] = Field(None, description="Generated search query")
    recommendation_type: str = Field(..., description="Type of recommendations generated")
    system_status: Dict[str, Any] = Field(..., description="System component status")

class SystemStatusResponse(BaseModel):
    """System status response model"""
    status: str = Field(..., description="Overall system status")
    components: Dict[str, Any] = Field(..., description="Component status details")
    data_status: Dict[str, Any] = Field(..., description="Data loading status")
    timestamp: float = Field(..., description="Status timestamp")

# Startup and shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global vector_db, llm_service, recommendation_engine, data_loaded
    
    logger.info("Starting up Job Recommendation Service...")
    
    try:
        # Initialize vector database
        logger.info("Initializing Chroma vector database...")
        vector_db = JobVectorDB()
        logger.info("✓ Vector database initialized")
        
        # Initialize LLM service
        logger.info("Initializing LLM service...")
        llm_service = create_llm_service()
        logger.info("✓ LLM service initialized")
        
        # Initialize recommendation engine
        logger.info("Initializing recommendation engine...")
        recommendation_engine = create_recommendation_engine()
        logger.info("✓ Recommendation engine initialized")
        
        # Load and setup data
        logger.info("Loading NCO job data...")
        await load_and_setup_data()
        data_loaded = True
        logger.info("✓ Data loading completed")
        
        logger.info("🚀 Job Recommendation Service startup completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Startup failed: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Job Recommendation Service...")
    logger.info("✓ Shutdown completed")

async def load_and_setup_data():
    """Load and setup job data in the vector database"""
    global vector_db, data_loaded
    
    try:
        # Load NCO data
        logger.info("Loading NCO job data...")
        jobs = load_nco_data()
        logger.info(f"Loaded {len(jobs)} job records")
        
        # Add jobs to vector database
        if vector_db and len(jobs) > 0:
            logger.info("Adding jobs to vector database...")
            vector_db.add_jobs(jobs)
            logger.info("✓ Jobs added to vector database")
        
        data_loaded = True
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        data_loaded = False
        raise

# Create FastAPI app with lifespan
app = FastAPI(
    title="Comprehensive Job Recommendation Service",
    description="AI-powered job recommendations with Chroma vector DB, LLM reasoning, and RIASEC personality matching",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include existing routers
app.include_router(recommendations.router, prefix="/api/v1")


# Dependency injection functions
def get_vector_db() -> JobVectorDB:
    """Get vector database instance"""
    if vector_db is None:
        raise HTTPException(status_code=503, detail="Vector database not available")
    return vector_db

def get_llm_service() -> LLMService:
    """Get LLM service instance"""
    if llm_service is None:
        raise HTTPException(status_code=503, detail="LLM service not available")
    return llm_service

def get_recommendation_engine() -> RecommendationEngine:
    """Get recommendation engine instance"""
    if recommendation_engine is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not available")
    return recommendation_engine

def check_data_loaded():
    """Check if data is loaded"""
    if not data_loaded:
        raise HTTPException(status_code=503, detail="Data not loaded yet")

# Enhanced API Endpoints
@app.get("/", response_model=Dict[str, Any])
async def root():
    """Enhanced root endpoint with system information"""
    return {
        "message": "Comprehensive Job Recommendation Service API",
        "version": "2.0.0",
        "description": "AI-powered job recommendations with Chroma vector DB, LLM reasoning, and RIASEC personality matching",
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
        "status": "/status",
        "endpoints": {
            "recommendations": "/api/v1/recommendations/recommend",
            "semantic_search": "/api/v2/semantic-search",
            "comprehensive": "/api/v2/comprehensive-recommendations",
            "system_status": "/status"
        }
    }

@app.get("/health", response_model=Dict[str, Any])
async def health_check():
    """Enhanced health check with component status"""
    global vector_db, llm_service, recommendation_engine, data_loaded
    
    components = {
        "vector_db": "available" if vector_db else "unavailable",
        "llm_service": "available" if llm_service else "unavailable", 
        "recommendation_engine": "available" if recommendation_engine else "unavailable",
        "data_loaded": "loaded" if data_loaded else "not_loaded"
    }
    
    overall_status = "healthy" if all([
        vector_db, llm_service, recommendation_engine, data_loaded
    ]) else "degraded"
    
    return {
        "status": overall_status,
        "service": "comprehensive-job-recommendation-service",
        "version": "2.0.0",
        "components": components,
        "timestamp": time.time()
    }

@app.get("/status", response_model=SystemStatusResponse)
async def system_status():
    """Comprehensive system status endpoint"""
    global vector_db, llm_service, recommendation_engine, data_loaded
    
    # Check component status
    components = {
        "vector_db": {
            "status": "available" if vector_db else "unavailable",
            "type": "ChromaDB",
            "description": "Vector database for job embeddings"
        },
        "llm_service": {
            "status": "available" if llm_service else "unavailable",
            "type": "OpenAI GPT-3.5-turbo",
            "description": "LLM service for reasoning and descriptions"
        },
        "recommendation_engine": {
            "status": "available" if recommendation_engine else "unavailable",
            "type": "Enhanced Recommendation Engine",
            "description": "Main recommendation processing engine"
        }
    }
    
    # Check data status
    data_status = {
        "nco_data_loaded": data_loaded,
        "vector_db_populated": vector_db is not None and data_loaded,
        "embeddings_ready": vector_db is not None and data_loaded
    }
    
    # Determine overall status
    all_components_ready = all([
        vector_db, llm_service, recommendation_engine, data_loaded
    ])
    
    overall_status = "operational" if all_components_ready else "degraded"
    
    return SystemStatusResponse(
        status=overall_status,
        components=components,
        data_status=data_status,
        timestamp=time.time()
    )

@app.post("/api/v2/semantic-search", response_model=Dict[str, Any])
async def semantic_search_endpoint(
    user_profile: UserProfileRequest,
    top_k: int = 10,
    vector_db: JobVectorDB = Depends(get_vector_db)
):
    """
    Enhanced semantic search endpoint using vector database.
    """
    check_data_loaded()
    
    start_time = time.time()
    
    try:
        logger.info(f"Semantic search request for RIASEC: {user_profile.riasec_code}")
        
        # Convert to dictionary for semantic search
        profile_dict = {
            "riasec_code": user_profile.riasec_code,
            "interest_clusters": user_profile.interest_clusters,
            "experience_level": user_profile.experience_level,
            "career_goals": user_profile.career_goals
        }
        
        # Perform semantic search
        try:
            from .recommendation_service import create_recommendation_service
        except ImportError:
            from recommendation_service import create_recommendation_service
        service = create_recommendation_service()
        matches = service.semantic_job_search(profile_dict)
        
        # Format results
        results = []
        for match in matches[:top_k]:
            results.append({
                "job_title": match["job_title"],
                "nco_code": match["nco_code"],
                "onet_title": match["onet_title"],
                "riasec_codes": match["riasec_codes"],
                "esco_label": match["esco_label"],
                "combined_score": match["combined_score"],
                "semantic_similarity": match["semantic_similarity"],
                "riasec_compatibility": match["riasec_compatibility"],
                "interest_alignment": match["interest_alignment"]
            })
        
        processing_time = time.time() - start_time
        
        return {
            "user_profile": {
                "riasec_code": user_profile.riasec_code,
                "interest_clusters": user_profile.interest_clusters,
                "total_interests": len(user_profile.interest_clusters)
            },
            "search_results": results,
            "total_found": len(results),
            "processing_time": processing_time,
            "search_type": "semantic_vector_search"
        }
        
    except Exception as e:
        logger.error(f"Error in semantic search: {e}")
        raise HTTPException(status_code=500, detail=f"Semantic search failed: {str(e)}")

@app.post("/api/v2/comprehensive-recommendations", response_model=ComprehensiveRecommendationResponse)
async def comprehensive_recommendations_endpoint(
    user_profile: UserProfileRequest,
    top_k: int = 5,
    include_reasoning: bool = True,
    include_descriptions: bool = True,
    include_career_advice: bool = False,
    recommendation_type: str = "detailed",
    engine: RecommendationEngine = Depends(get_recommendation_engine)
):
    """
    Comprehensive recommendations endpoint with full end-to-end flow.
    """
    check_data_loaded()
    
    start_time = time.time()
    
    try:
        logger.info(f"Comprehensive recommendation request for RIASEC: {user_profile.riasec_code}")
        
        # Convert request to internal user profile
        try:
            from .recommendation_engine import UserProfile, RecommendationType
        except ImportError:
            from recommendation_engine import UserProfile, RecommendationType
        
        internal_profile = UserProfile(
            riasec_code=user_profile.riasec_code,
            interest_clusters=user_profile.interest_clusters,
            experience_level=user_profile.experience_level,
            education_level=user_profile.education_level,
            career_goals=user_profile.career_goals,
            location_preferences=user_profile.location_preferences,
            salary_expectations=user_profile.salary_expectations
        )
        
        # Determine recommendation type
        rec_type = RecommendationType(recommendation_type)
        
        # Get comprehensive recommendations
        response = engine.get_recommendations(internal_profile, rec_type)
        
        # Convert to API response format
        api_recommendations = []
        for match in response.recommendations[:top_k]:
            # Extract skills from job description if available
            skills = []
            if match.job_description and match.job_description.training_required:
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
                llm_reasoning=match.personalized_reasoning.overall_fit if match.personalized_reasoning and include_reasoning else None,
                job_description=match.job_description.description if match.job_description and include_descriptions else None,
                career_advice=match.career_advice if include_career_advice else None,
                skills=skills if skills else None,
                growth_potential="High" if match.overall_match_score > 0.7 else "Medium" if match.overall_match_score > 0.4 else "Low"
            )
            api_recommendations.append(api_rec)
        
        # Create user profile response
        user_profile_response = {
            "riasec_code": user_profile.riasec_code,
            "interest_clusters": user_profile.interest_clusters,
            "total_interests": len(user_profile.interest_clusters),
            "experience_level": user_profile.experience_level,
            "career_goals": user_profile.career_goals
        }
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Get system status
        system_status = {
            "vector_db": "available" if vector_db else "unavailable",
            "llm_service": "available" if llm_service else "unavailable",
            "data_loaded": data_loaded
        }
        
        # Create final response
        api_response = ComprehensiveRecommendationResponse(
            user_profile=user_profile_response,
            recommendations=api_recommendations,
            total_found=len(api_recommendations),
            processing_time=processing_time,
            search_query=response.search_metadata.get("search_query"),
            recommendation_type=recommendation_type,
            system_status=system_status
        )
        
        logger.info(f"Generated {len(api_recommendations)} comprehensive recommendations in {processing_time:.2f}s")
        return api_response
        
    except ValueError as e:
        logger.error(f"Invalid request parameters: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        logger.error(f"Error generating comprehensive recommendations: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/api/v2/interest-clusters", response_model=Dict[str, Any])
async def get_interest_clusters():
    """Get available interest clusters"""
    try:
        from data_loader import InterestClusterMatcher
        
        # Create temporary matcher to get clusters
        matcher = InterestClusterMatcher([])
        clusters = matcher.get_available_clusters()
        
        return {
            "interest_clusters": clusters,
            "total_clusters": len(clusters),
            "description": "Available interest clusters for job matching"
        }
    
    except Exception as e:
        logger.error(f"Error getting interest clusters: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve interest clusters")

@app.get("/api/v2/riasec/{code}", response_model=Dict[str, Any])
async def get_riasec_explanation(code: str, llm: LLMService = Depends(get_llm_service)):
    """Get detailed RIASEC code explanation"""
    try:
        # Validate RIASEC code
        if not code or len(code) > 6:
            raise HTTPException(status_code=400, detail="Invalid RIASEC code")
        
        # Get explanation from LLM service
        explanation = llm.explain_riasec_code(code)
        
        return {
            "riasec_code": explanation.riasec_code,
            "personality_traits": explanation.personality_traits,
            "work_preferences": explanation.work_preferences,
            "career_paths": explanation.career_paths,
            "strengths": explanation.strengths,
            "development_areas": explanation.development_areas,
            "description": f"Detailed analysis of RIASEC personality type: {code}"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting RIASEC explanation: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve RIASEC explanation")

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Enhanced global exception handler"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "error_type": type(exc).__name__,
            "timestamp": time.time()
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
