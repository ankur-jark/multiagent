"""
LLM Service for job recommendations using OpenAI GPT-3.5-turbo.
Provides reasoning, descriptions, and explanations for job matching.
"""

from openai import OpenAI
from typing import List, Dict, Any, Optional
import logging
from pydantic import BaseModel, Field
import json
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class JobDescription(BaseModel):
    """Model for generated job description"""
    title: str = Field(..., description="Job title")
    description: str = Field(..., description="Detailed job description")
    day_at_work: str = Field(..., description="What a typical day looks like")
    income_scope: str = Field(..., description="Income and future scope")
    challenges: str = Field(..., description="Key challenges in this role")
    preparation: str = Field(..., description="How to prepare for this role")
    min_qualification: str = Field(..., description="Minimum qualification required")
    training_required: str = Field(..., description="Training and skills needed")
    work_experience: str = Field(..., description="Desirable work experience")


class MatchingReasoning(BaseModel):
    """Model for matching reasoning between user and job"""
    user_profile: str = Field(..., description="User's RIASEC profile and interests")
    job_title: str = Field(..., description="Job title being matched")
    riasec_match: str = Field(..., description="RIASEC compatibility explanation")
    interest_match: str = Field(..., description="Interest cluster compatibility")
    overall_fit: str = Field(..., description="Overall fit assessment")
    strengths: List[str] = Field(..., description="Key strengths for this match")
    considerations: List[str] = Field(..., description="Things to consider")


class RIASECExplanation(BaseModel):
    """Model for RIASEC code explanation"""
    riasec_code: str = Field(..., description="RIASEC code being explained")
    personality_traits: List[str] = Field(..., description="Key personality traits")
    work_preferences: List[str] = Field(..., description="Work environment preferences")
    career_paths: List[str] = Field(..., description="Suitable career paths")
    strengths: List[str] = Field(..., description="Key strengths")
    development_areas: List[str] = Field(..., description="Areas for development")


class LLMService:
    """LLM service for job recommendations using OpenAI"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-3.5-turbo"):
        """
        Initialize the LLM service.
        
        Args:
            api_key: OpenAI API key (if not provided, uses environment variable)
            model: OpenAI model to use
        """
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=self.api_key)
        
        logger.info(f"LLM Service initialized with model: {model}")
    
    def _make_openai_request(self, messages: List[Dict[str, str]], max_tokens: int = 1000) -> str:
        """
        Make a request to OpenAI API.
        
        Args:
            messages: List of messages for the conversation
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated response text
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.7,
                top_p=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0
            )
            
            return response.choices[0].message.content.strip()
        
        except Exception as e:
            logger.error(f"OpenAI API request failed: {e}")
            raise
    
    def generate_job_description(self, 
                                job_title: str,
                                onet_title: str,
                                riasec_codes: str,
                                esco_label: str,
                                nco_code: str) -> JobDescription:
        """
        Generate a comprehensive job description.
        
        Args:
            job_title: NCO job title
            onet_title: O*NET job title
            riasec_codes: RIASEC personality codes
            esco_label: ESCO job label
            nco_code: NCO job code
            
        Returns:
            JobDescription object with generated content
        """
        logger.info(f"Generating job description for: {job_title}")
        
        prompt = f"""
        Generate a comprehensive job description for the following position:
        
        Job Title: {job_title}
        O*NET Title: {onet_title}
        RIASEC Codes: {riasec_codes}
        ESCO Label: {esco_label}
        NCO Code: {nco_code}
        
        Please provide a detailed response in JSON format with the following structure:
        {{
            "title": "Job title",
            "description": "Detailed job description (2-3 paragraphs)",
            "day_at_work": "What a typical day looks like (1-2 paragraphs)",
            "income_scope": "Income range and future career scope (1 paragraph)",
            "challenges": "Key challenges in this role (1 paragraph)",
            "preparation": "How to prepare for this role (1 paragraph)",
            "min_qualification": "Minimum qualification required",
            "training_required": "Training and skills needed (1 paragraph)",
            "work_experience": "Desirable work experience (1 paragraph)"
        }}
        
        Make the content professional, informative, and tailored to the specific role.
        Focus on practical information that would help someone understand the job.
        """
        
        messages = [
            {"role": "system", "content": "You are a career counselor and job description expert. Generate detailed, accurate, and helpful job descriptions."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._make_openai_request(messages, max_tokens=1500)
            
            # Parse JSON response
            job_data = json.loads(response)
            
            return JobDescription(**job_data)
        
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            # Return a fallback description
            return self._create_fallback_description(job_title, onet_title, riasec_codes)
        
        except Exception as e:
            logger.error(f"Error generating job description: {e}")
            return self._create_fallback_description(job_title, onet_title, riasec_codes)
    
    def _create_fallback_description(self, job_title: str, onet_title: str, riasec_codes: str) -> JobDescription:
        """Create a fallback job description when LLM fails"""
        return JobDescription(
            title=job_title,
            description=f"This is a {job_title} position. The role involves professional work in the {onet_title} field, suitable for individuals with {riasec_codes} personality traits.",
            day_at_work="A typical day involves professional responsibilities and tasks related to the role.",
            income_scope="Income varies based on experience, location, and industry standards.",
            challenges="Key challenges include adapting to industry requirements and maintaining professional standards.",
            preparation="Prepare by gaining relevant education and experience in the field.",
            min_qualification="Minimum qualification requirements vary by employer and role level.",
            training_required="Ongoing training and skill development are important for career growth.",
            work_experience="Relevant work experience in the field is desirable."
        )
    
    def generate_matching_reasoning(self,
                                  user_riasec: str,
                                  user_interests: List[str],
                                  job_title: str,
                                  job_riasec: str,
                                  job_esco_label: str,
                                  similarity_score: float) -> MatchingReasoning:
        """
        Generate reasoning for why a job matches a user's profile.
        
        Args:
            user_riasec: User's RIASEC code
            user_interests: User's interest clusters
            job_title: Job title
            job_riasec: Job's RIASEC code
            job_esco_label: Job's ESCO label
            similarity_score: Similarity score between user and job
            
        Returns:
            MatchingReasoning object with detailed explanation
        """
        logger.info(f"Generating matching reasoning for user {user_riasec} and job {job_title}")
        
        prompt = f"""
        Analyze why this job would be a good match for this user profile:
        
        USER PROFILE:
        - RIASEC Code: {user_riasec}
        - Interest Areas: {', '.join(user_interests)}
        
        JOB DETAILS:
        - Job Title: {job_title}
        - Job RIASEC Code: {job_riasec}
        - ESCO Label: {job_esco_label}
        - Similarity Score: {similarity_score:.3f}
        
        Provide a detailed analysis in JSON format:
        {{
            "user_profile": "Brief description of the user's profile",
            "job_title": "Job title being analyzed",
            "riasec_match": "Explanation of RIASEC compatibility (2-3 sentences)",
            "interest_match": "Explanation of interest cluster compatibility (2-3 sentences)",
            "overall_fit": "Overall assessment of the match (2-3 sentences)",
            "strengths": ["strength1", "strength2", "strength3"],
            "considerations": ["consideration1", "consideration2", "consideration3"]
        }}
        
        Be specific about the personality traits and interests that align.
        """
        
        messages = [
            {"role": "system", "content": "You are a career counselor specializing in RIASEC personality matching and career guidance. Provide detailed, accurate analysis of job-user compatibility."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._make_openai_request(messages, max_tokens=1200)
            
            # Parse JSON response
            reasoning_data = json.loads(response)
            
            return MatchingReasoning(**reasoning_data)
        
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            return self._create_fallback_reasoning(user_riasec, user_interests, job_title, job_riasec, similarity_score)
        
        except Exception as e:
            logger.error(f"Error generating matching reasoning: {e}")
            return self._create_fallback_reasoning(user_riasec, user_interests, job_title, job_riasec, similarity_score)
    
    def _create_fallback_reasoning(self, user_riasec: str, user_interests: List[str], job_title: str, job_riasec: str, similarity_score: float) -> MatchingReasoning:
        """Create fallback matching reasoning when LLM fails"""
        return MatchingReasoning(
            user_profile=f"User with {user_riasec} personality type interested in {', '.join(user_interests)}",
            job_title=job_title,
            riasec_match=f"The user's {user_riasec} personality shows compatibility with the job's {job_riasec} requirements.",
            interest_match=f"The user's interests in {', '.join(user_interests)} align with this career path.",
            overall_fit=f"This job appears to be a good match based on personality and interest alignment.",
            strengths=["Personality compatibility", "Interest alignment", "Career potential"],
            considerations=["Further research recommended", "Consider additional training", "Evaluate long-term goals"]
        )
    
    def explain_riasec_code(self, riasec_code: str) -> RIASECExplanation:
        """
        Generate detailed explanation of a RIASEC code.
        
        Args:
            riasec_code: RIASEC personality code (e.g., "IRE", "RIA")
            
        Returns:
            RIASECExplanation object with detailed analysis
        """
        logger.info(f"Generating RIASEC explanation for code: {riasec_code}")
        
        # RIASEC code meanings
        riasec_meanings = {
            "R": "Realistic - Practical, hands-on, technical",
            "I": "Investigative - Analytical, scientific, research-oriented",
            "A": "Artistic - Creative, expressive, original",
            "S": "Social - Helpful, caring, people-oriented",
            "E": "Enterprising - Leadership, business, persuasive",
            "C": "Conventional - Organized, detail-oriented, structured"
        }
        
        prompt = f"""
        Provide a detailed explanation of the RIASEC personality code: {riasec_code}
        
        RIASEC Code Meanings:
        {chr(10).join([f"- {k}: {v}" for k, v in riasec_meanings.items()])}
        
        Please analyze this specific combination and provide a response in JSON format:
        {{
            "riasec_code": "{riasec_code}",
            "personality_traits": ["trait1", "trait2", "trait3", "trait4"],
            "work_preferences": ["preference1", "preference2", "preference3"],
            "career_paths": ["career1", "career2", "career3", "career4"],
            "strengths": ["strength1", "strength2", "strength3"],
            "development_areas": ["area1", "area2", "area3"]
        }}
        
        Focus on how the combination of these personality types creates a unique profile.
        """
        
        messages = [
            {"role": "system", "content": "You are a career counselor and personality assessment expert specializing in RIASEC theory. Provide detailed, accurate explanations of personality codes."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._make_openai_request(messages, max_tokens=1000)
            
            # Parse JSON response
            explanation_data = json.loads(response)
            
            return RIASECExplanation(**explanation_data)
        
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            return self._create_fallback_riasec_explanation(riasec_code)
        
        except Exception as e:
            logger.error(f"Error generating RIASEC explanation: {e}")
            return self._create_fallback_riasec_explanation(riasec_code)
    
    def _create_fallback_riasec_explanation(self, riasec_code: str) -> RIASECExplanation:
        """Create fallback RIASEC explanation when LLM fails"""
        return RIASECExplanation(
            riasec_code=riasec_code,
            personality_traits=["Analytical", "Practical", "Goal-oriented"],
            work_preferences=["Structured environment", "Clear objectives", "Professional growth"],
            career_paths=["Technical roles", "Professional services", "Management"],
            strengths=["Problem-solving", "Attention to detail", "Professional competence"],
            development_areas=["Communication skills", "Leadership development", "Industry knowledge"]
        )
    
    def generate_career_advice(self, 
                             user_riasec: str,
                             user_interests: List[str],
                             top_jobs: List[Dict[str, Any]]) -> str:
        """
        Generate personalized career advice based on user profile and top job matches.
        
        Args:
            user_riasec: User's RIASEC code
            user_interests: User's interest clusters
            top_jobs: List of top job matches with metadata
            
        Returns:
            Personalized career advice text
        """
        logger.info(f"Generating career advice for user {user_riasec}")
        
        jobs_summary = "\n".join([
            f"- {job['metadata']['nco_2015_title']} (RIASEC: {job['metadata']['onet_riasec']}, Similarity: {job['similarity']:.3f})"
            for job in top_jobs[:5]
        ])
        
        prompt = f"""
        Provide personalized career advice for this user profile:
        
        USER PROFILE:
        - RIASEC Code: {user_riasec}
        - Interest Areas: {', '.join(user_interests)}
        
        TOP JOB MATCHES:
        {jobs_summary}
        
        Please provide comprehensive career advice in 3-4 paragraphs covering:
        1. Career direction and path recommendations
        2. Skills to develop
        3. Education and training suggestions
        4. Long-term career planning advice
        
        Make it personalized, practical, and encouraging.
        """
        
        messages = [
            {"role": "system", "content": "You are an experienced career counselor providing personalized, practical career advice based on personality assessments and job market analysis."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._make_openai_request(messages, max_tokens=800)
            return response
        
        except Exception as e:
            logger.error(f"Error generating career advice: {e}")
            return "Based on your profile, I recommend exploring careers that align with your personality type and interests. Consider gaining relevant experience and education in your areas of interest."
    
    def generate_match_reasoning(self, 
                               user_riasec: str,
                               job_data: Dict[str, Any]) -> str:
        """
        Generate personalized reasoning explaining why a job matches the user's RIASEC profile.
        
        Args:
            user_riasec: User's RIASEC personality code
            job_data: Job data dictionary with metadata
            
        Returns:
            Personalized reasoning text explaining the match
        """
        logger.info(f"Generating match reasoning for user {user_riasec} and job {job_data.get('job_title', 'Unknown')}")
        
        # Extract job information
        job_title = job_data.get('job_title', 'Unknown Job')
        onet_title = job_data.get('onet_title', '')
        job_riasec = job_data.get('riasec_codes', '')
        esco_label = job_data.get('esco_label', '')
        match_score = job_data.get('match_score', 0.0)
        semantic_similarity = job_data.get('semantic_similarity', 0.0)
        riasec_compatibility = job_data.get('riasec_compatibility', 0.0)
        interest_alignment = job_data.get('interest_alignment', 0.0)
        
        # RIASEC code meanings for context
        riasec_meanings = {
            "R": "Realistic - Practical, hands-on, technical, working with tools and machines",
            "I": "Investigative - Analytical, scientific, research-oriented, problem-solving",
            "A": "Artistic - Creative, expressive, original, working with ideas and aesthetics",
            "S": "Social - Helpful, caring, people-oriented, working with others",
            "E": "Enterprising - Leadership, business, persuasive, working with people and data",
            "C": "Conventional - Organized, detail-oriented, structured, working with data and systems"
        }
        
        # Create detailed prompt for match reasoning
        prompt = f"""
        Analyze why this job would be a good match for this user's RIASEC personality profile.
        
        USER PROFILE:
        - RIASEC Code: {user_riasec}
        - Personality Traits: {', '.join([riasec_meanings.get(letter, letter) for letter in user_riasec.upper()])}
        
        JOB DETAILS:
        - Job Title: {job_title}
        - O*NET Title: {onet_title}
        - Job RIASEC Code: {job_riasec}
        - ESCO Label: {esco_label}
        
        MATCH SCORES:
        - Overall Match Score: {match_score:.3f}
        - Semantic Similarity: {semantic_similarity:.3f}
        - RIASEC Compatibility: {riasec_compatibility:.3f}
        - Interest Alignment: {interest_alignment:.3f}
        
        Please provide a detailed, personalized explanation (2-3 paragraphs) covering:
        
        1. RIASEC Code Alignment Analysis:
           - How the user's {user_riasec} personality traits align with the job's {job_riasec} requirements
           - Specific personality traits that make this a good match
           - Any potential personality conflicts or challenges
        
        2. Job Fit Assessment:
           - Why this specific role would suit someone with {user_riasec} personality
           - How the job responsibilities align with the user's natural tendencies
           - What aspects of the role would be most engaging for this personality type
        
        3. Career Development Potential:
           - How this role could help develop the user's strengths
           - Career growth opportunities that align with their personality
           - Skills and experiences they would gain
        
        Make the explanation personal, specific, and actionable. Focus on the unique combination of 
        personality traits in {user_riasec} and how they relate to this particular job.
        """
        
        messages = [
            {"role": "system", "content": "You are an expert career counselor specializing in RIASEC personality theory and job matching. Provide detailed, personalized, and actionable explanations of why specific jobs match user personality profiles. Be specific about personality traits and job requirements."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._make_openai_request(messages, max_tokens=800)
            return response
        
        except Exception as e:
            logger.error(f"Error generating match reasoning: {e}")
            # Return fallback reasoning
            return self._create_fallback_match_reasoning(user_riasec, job_data)
    
    def _create_fallback_match_reasoning(self, user_riasec: str, job_data: Dict[str, Any]) -> str:
        """Create fallback match reasoning when LLM fails"""
        job_title = job_data.get('job_title', 'this position')
        job_riasec = job_data.get('riasec_codes', '')
        match_score = job_data.get('match_score', 0.0)
        
        return f"""
        Based on your {user_riasec} personality profile, {job_title} appears to be a good career match. 
        
        Your {user_riasec} personality traits align well with the {job_riasec} requirements of this role. 
        The match score of {match_score:.3f} indicates strong compatibility between your personality 
        and the job requirements.
        
        This position would likely engage your natural strengths and provide opportunities for 
        professional growth that align with your personality type. Consider this role as a 
        potential career path that matches your interests and abilities.
        """
    
    def generate_job_description(self, job_title: str, job_context: Dict[str, Any] = None) -> str:
        """
        Generate an engaging and comprehensive job description using LLM.
        
        Args:
            job_title: The job title to generate description for
            job_context: Dictionary containing job context data from NCO_ONET
            
        Returns:
            Comprehensive job description text
        """
        logger.info(f"Generating engaging job description for: {job_title}")
        
        # Extract context information
        onet_title = job_context.get('onet_title', '') if job_context else ''
        riasec_codes = job_context.get('riasec_codes', '') if job_context else ''
        esco_label = job_context.get('esco_label', '') if job_context else ''
        nco_code = job_context.get('nco_code', '') if job_context else ''
        
        # RIASEC code meanings for context
        riasec_meanings = {
            "R": "Realistic - Practical, hands-on, technical work",
            "I": "Investigative - Analytical, research-oriented, problem-solving",
            "A": "Artistic - Creative, expressive, original work",
            "S": "Social - People-oriented, helping, caring work",
            "E": "Enterprising - Leadership, business, persuasive work",
            "C": "Conventional - Organized, structured, detail-oriented work"
        }
        
        # Create personality context
        personality_context = ""
        if riasec_codes:
            personality_traits = [riasec_meanings.get(letter, letter) for letter in riasec_codes.upper()]
            personality_context = f"Personality Requirements: {', '.join(personality_traits)}"
        
        # Create comprehensive prompt
        prompt = f"""
        Create an engaging, comprehensive job description for the following position:
        
        JOB INFORMATION:
        - Job Title: {job_title}
        - O*NET Title: {onet_title}
        - NCO Code: {nco_code}
        - ESCO Label: {esco_label}
        - {personality_context}
        
        Please create a detailed job description that includes:
        
        1. **Overview & Purpose** (1-2 paragraphs):
           - What this role is about and its importance
           - Key objectives and impact of the position
        
        2. **Day-to-Day Tasks** (2-3 paragraphs):
           - Typical daily responsibilities and activities
           - Core tasks and duties performed regularly
           - Work environment and collaboration aspects
        
        3. **Required Skills & Qualifications** (1-2 paragraphs):
           - Technical skills and competencies needed
           - Educational requirements and certifications
           - Soft skills and personal attributes
           - Experience level expectations
        
        4. **Career Path & Growth Opportunities** (1-2 paragraphs):
           - Potential career advancement paths
           - Skills development opportunities
           - Industry growth prospects
           - Long-term career trajectory
        
        5. **Why This Role Matters** (1 paragraph):
           - Impact on organization and society
           - Professional fulfillment aspects
           - Unique benefits of this career path
        
        Make the description:
        - Engaging and inspiring
        - Specific to this exact role
        - Professional yet accessible
        - Actionable for job seekers
        - Comprehensive but concise (aim for 800-1200 words total)
        
        Write in a professional tone that would appeal to both entry-level and experienced candidates.
        """
        
        messages = [
            {"role": "system", "content": "You are an expert career counselor and job description writer. Create engaging, comprehensive, and accurate job descriptions that help candidates understand what the role involves, what skills are needed, and what career opportunities it offers. Be specific, professional, and inspiring."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._make_openai_request(messages, max_tokens=1500)
            return response
        
        except Exception as e:
            logger.error(f"Error generating job description: {e}")
            # Return fallback description
            return self._create_fallback_job_description(job_title, job_context)
    
    def _create_fallback_job_description(self, job_title: str, job_context: Dict[str, Any] = None) -> str:
        """Create fallback job description when LLM fails"""
        onet_title = job_context.get('onet_title', '') if job_context else ''
        riasec_codes = job_context.get('riasec_codes', '') if job_context else ''
        
        return f"""
        **{job_title}**
        
        **Overview & Purpose:**
        This is a professional role in the {onet_title} field. The position involves important work that contributes to organizational success and provides opportunities for professional growth.
        
        **Day-to-Day Tasks:**
        Daily responsibilities include core job functions related to {onet_title}. You'll work on various tasks that require attention to detail and professional competence. The role involves both independent work and collaboration with team members.
        
        **Required Skills & Qualifications:**
        This position requires relevant education and experience in the field. Key skills include problem-solving, communication, and technical competencies. A professional attitude and willingness to learn are essential.
        
        **Career Path & Growth Opportunities:**
        This role offers opportunities for career advancement and skill development. You can grow within the organization and develop expertise in your field. The position provides a foundation for long-term career success.
        
        **Why This Role Matters:**
        This position plays an important role in the organization and offers the chance to make a meaningful contribution while developing your professional skills and advancing your career.
        """
    
    def batch_generate_descriptions(self, jobs: List[Dict[str, Any]], batch_size: int = 5) -> List[JobDescription]:
        """
        Generate job descriptions for multiple jobs in batches.
        
        Args:
            jobs: List of job dictionaries with metadata
            batch_size: Number of jobs to process in each batch
            
        Returns:
            List of JobDescription objects
        """
        logger.info(f"Generating descriptions for {len(jobs)} jobs in batches of {batch_size}")
        
        descriptions = []
        
        for i in range(0, len(jobs), batch_size):
            batch = jobs[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}: jobs {i} to {i + len(batch) - 1}")
            
            for job in batch:
                try:
                    description = self.generate_job_description(
                        job_title=job['metadata']['nco_2015_title'],
                        onet_title=job['metadata']['onet_title'],
                        riasec_codes=job['metadata']['onet_riasec'],
                        esco_label=job['metadata']['esco_preferred_label'],
                        nco_code=job['metadata']['nco_2015_code']
                    )
                    descriptions.append(description)
                
                except Exception as e:
                    logger.error(f"Error generating description for {job['metadata']['nco_2015_title']}: {e}")
                    # Add fallback description
                    fallback = self._create_fallback_description(
                        job['metadata']['nco_2015_title'],
                        job['metadata']['onet_title'],
                        job['metadata']['onet_riasec']
                    )
                    descriptions.append(fallback)
        
        return descriptions


# Convenience function for easy usage
def create_llm_service(api_key: Optional[str] = None, model: str = "gpt-3.5-turbo") -> LLMService:
    """
    Create an LLM service instance.
    
    Args:
        api_key: OpenAI API key (optional, uses environment variable if not provided)
        model: OpenAI model to use
        
    Returns:
        LLMService instance
    """
    return LLMService(api_key=api_key, model=model)


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Test LLM service functionality")
    parser.add_argument("--api-key", type=str, help="OpenAI API key")
    parser.add_argument("--test-type", choices=["description", "reasoning", "riasec", "advice", "match_reasoning", "job_description"], 
                       default="description", help="Type of test to run")
    args = parser.parse_args()
    
    try:
        # Initialize LLM service
        llm_service = create_llm_service(api_key=args.api_key)
        
        if args.test_type == "description":
            # Test job description generation
            print("Testing job description generation...")
            description = llm_service.generate_job_description(
                job_title="Software Developer",
                onet_title="Software Developers, Applications",
                riasec_codes="ICR",
                esco_label="software developer",
                nco_code="2512"
            )
            print(f"Generated description for: {description.title}")
            print(f"Description: {description.description[:200]}...")
        
        elif args.test_type == "reasoning":
            # Test matching reasoning
            print("Testing matching reasoning...")
            reasoning = llm_service.generate_matching_reasoning(
                user_riasec="IRE",
                user_interests=["Technology & Innovation", "Engineering & Technical"],
                job_title="Software Developer",
                job_riasec="ICR",
                job_esco_label="software developer",
                similarity_score=0.85
            )
            print(f"Reasoning for {reasoning.job_title}:")
            print(f"RIASEC Match: {reasoning.riasec_match}")
            print(f"Overall Fit: {reasoning.overall_fit}")
        
        elif args.test_type == "riasec":
            # Test RIASEC explanation
            print("Testing RIASEC explanation...")
            explanation = llm_service.explain_riasec_code("IRE")
            print(f"RIASEC Code: {explanation.riasec_code}")
            print(f"Personality Traits: {', '.join(explanation.personality_traits)}")
            print(f"Career Paths: {', '.join(explanation.career_paths)}")
        
        elif args.test_type == "advice":
            # Test career advice
            print("Testing career advice generation...")
            advice = llm_service.generate_career_advice(
                user_riasec="IRE",
                user_interests=["Technology & Innovation"],
                top_jobs=[
                    {
                        "metadata": {
                            "nco_2015_title": "Software Developer",
                            "onet_riasec": "ICR"
                        },
                        "similarity": 0.85
                    }
                ]
            )
            print(f"Career Advice: {advice[:200]}...")
        
        elif args.test_type == "match_reasoning":
            # Test match reasoning
            print("Testing match reasoning generation...")
            job_data = {
                "job_title": "Software Developer",
                "onet_title": "Software Developers, Applications",
                "riasec_codes": "ICR",
                "esco_label": "software developer",
                "match_score": 0.85,
                "semantic_similarity": 0.75,
                "riasec_compatibility": 0.67,
                "interest_alignment": 0.80
            }
            
            reasoning = llm_service.generate_match_reasoning("IRE", job_data)
            print(f"Match Reasoning: {reasoning[:300]}...")
        
        elif args.test_type == "job_description":
            # Test job description generation
            print("Testing job description generation...")
            job_context = {
                "onet_title": "Software Developers, Applications",
                "riasec_codes": "ICR",
                "esco_label": "software developer",
                "nco_code": "2513.01"
            }
            
            description = llm_service.generate_job_description("Software Developer", job_context)
            print(f"Job Description: {description[:300]}...")
        
        print("LLM service test completed successfully!")
    
    except Exception as e:
        print(f"Error testing LLM service: {e}")
        print("Make sure you have set the OPENAI_API_KEY environment variable or passed --api-key")
