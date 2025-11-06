"""
LLM-as-a-Judge Evaluators

This module contains LLM-based evaluators for assessing the quality of assistant responses.
Each evaluator returns an Evaluation object with a score and reasoning.
"""

import os
from openai import OpenAI
from langfuse import Evaluation


def similarity_evaluator(*, input, output, expected_output, **kwargs):
    """
    LLM-as-a-Judge evaluator that compares assistant response to expected answer.

    Uses an LLM to judge semantic similarity and correctness, going beyond simple
    string matching to understand if the answer conveys the same information.

    Args:
        input: The input data (contains the query)
        output: The assistant's actual response
        expected_output: The ground truth/desired answer
        **kwargs: Additional arguments

    Returns:
        Evaluation object with score (0-1) and reasoning
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    query = input.get("query", "") if isinstance(input, dict) else str(input)

    evaluation_prompt = f"""You are an expert evaluator assessing the quality of AI assistant responses.

Compare the assistant's response to the expected answer and rate how similar and correct it is.

USER QUERY:
{query}

EXPECTED ANSWER (Ground Truth):
{expected_output}

ASSISTANT'S ACTUAL RESPONSE:
{output}

EVALUATION CRITERIA:
- Does the assistant's response contain the same key information as the expected answer?
- Is the response factually correct?
- Does it address all important points from the expected answer?
- Minor wording differences are acceptable if the meaning is preserved

Provide a score from 0 to 1:
- 1.0: Perfect match - all key information present and correct
- 0.8-0.9: Excellent - most information correct, minor gaps
- 0.6-0.7: Good - main points covered but missing some details
- 0.4-0.5: Fair - partially correct but significant gaps
- 0.2-0.3: Poor - mostly incorrect or missing information
- 0.0-0.1: Very poor - completely wrong or irrelevant

Respond in this exact format:
SCORE: [your score as a number between 0 and 1]
REASONING: [2-3 sentences explaining your score]"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": evaluation_prompt}],
            temperature=0.0
        )

        result = response.choices[0].message.content

        # Parse the response
        score_line = [line for line in result.split("\n") if line.startswith("SCORE:")][0]
        reasoning_line = [line for line in result.split("\n") if line.startswith("REASONING:")][0]

        score = float(score_line.replace("SCORE:", "").strip())
        reasoning = reasoning_line.replace("REASONING:", "").strip()

        return Evaluation(
            name="similarity_score",
            value=score,
            comment=reasoning
        )

    except Exception as e:
        # Return a default evaluation if something goes wrong
        return Evaluation(
            name="similarity_score",
            value=0.0,
            comment=f"Error during evaluation: {str(e)}"
        )


def conciseness_evaluator(*, output, **kwargs):
    """
    LLM-as-a-Judge evaluator that assesses response conciseness.

    Checks if the response is appropriately brief while still being complete.

    Args:
        output: The assistant's response
        **kwargs: Additional arguments

    Returns:
        Evaluation object with score (0-1) and reasoning
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    evaluation_prompt = f"""You are a STRICT evaluator assessing the conciseness of an AI assistant's response.

ASSISTANT'S RESPONSE:
{output}

EVALUATION CRITERIA (BE STRICT):
- Is the response as brief as possible while maintaining clarity?
- Does EVERY sentence add essential information?
- Could any part be shortened without losing meaning?
- Are there ANY redundant phrases or repetitive explanations?

Provide a score from 0 to 1 (BE HARSH):
- 1.0: Perfect - absolutely no wasted words, every sentence essential
- 0.7-0.9: Good - mostly concise but 1-2 sentences could be shorter
- 0.5-0.6: Fair - some unnecessary elaboration present
- 0.3-0.4: Verbose - significant redundancy or unnecessary detail
- 0.1-0.2: Too verbose - excessive unnecessary content
- 0.0: Extremely verbose or rambling

Respond in this exact format:
SCORE: [your score as a number between 0 and 1]
REASONING: [2-3 sentences explaining your score, identifying specific verbosity]"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": evaluation_prompt}],
            temperature=0.0
        )

        result = response.choices[0].message.content

        # Parse the response
        score_line = [line for line in result.split("\n") if line.startswith("SCORE:")][0]
        reasoning_line = [line for line in result.split("\n") if line.startswith("REASONING:")][0]

        score = float(score_line.replace("SCORE:", "").strip())
        reasoning = reasoning_line.replace("REASONING:", "").strip()

        return Evaluation(
            name="conciseness_score",
            value=score,
            comment=reasoning
        )

    except Exception as e:
        return Evaluation(
            name="conciseness_score",
            value=0.0,
            comment=f"Error during evaluation: {str(e)}"
        )


def citation_quality_evaluator(*, output, **kwargs):
    """
    LLM-as-a-Judge evaluator that assesses citation and reference quality.

    Checks if the response includes appropriate references, URLs, or citations
    when needed.

    Args:
        output: The assistant's response
        **kwargs: Additional arguments

    Returns:
        Evaluation object with score (0-1) and reasoning
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    evaluation_prompt = f"""You are evaluating the citation quality of an AI assistant's response.

ASSISTANT'S RESPONSE:
{output}

EVALUATION CRITERIA:
- Does the response include citations, references, or sources where appropriate?
- Are URLs or references properly formatted?
- For factual/legal information, are sources mentioned?
- Note: Not all answers require citations - use judgment

Provide a score from 0 to 1:
- 1.0: Excellent - appropriate citations/references included
- 0.8-0.9: Good - some citations present
- 0.6-0.7: Adequate - minimal but acceptable references
- 0.4-0.5: Fair - citations would improve the answer
- 0.2-0.3: Poor - missing important citations
- 0.0-0.1: No citations when clearly needed
- N/A: If citations are not applicable for this type of answer, give 1.0

Respond in this exact format:
SCORE: [your score as a number between 0 and 1]
REASONING: [2-3 sentences explaining your score]"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": evaluation_prompt}],
            temperature=0.0
        )

        result = response.choices[0].message.content

        # Parse the response
        score_line = [line for line in result.split("\n") if line.startswith("SCORE:")][0]
        reasoning_line = [line for line in result.split("\n") if line.startswith("REASONING:")][0]

        score = float(score_line.replace("SCORE:", "").strip())
        reasoning = reasoning_line.replace("REASONING:", "").strip()

        return Evaluation(
            name="citation_quality_score",
            value=score,
            comment=reasoning
        )

    except Exception as e:
        return Evaluation(
            name="citation_quality_score",
            value=0.0,
            comment=f"Error during evaluation: {str(e)}"
        )


def completeness_evaluator(*, input, output, expected_output, **kwargs):
    """
    LLM-as-a-Judge evaluator that assesses response completeness.

    Checks if all aspects of the question are addressed comprehensively.

    Args:
        input: The input data (contains the query)
        output: The assistant's response
        expected_output: The ground truth answer (for reference)
        **kwargs: Additional arguments

    Returns:
        Evaluation object with score (0-1) and reasoning
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    query = input.get("query", "") if isinstance(input, dict) else str(input)

    evaluation_prompt = f"""You are evaluating the completeness of an AI assistant's response.

USER QUERY:
{query}

EXPECTED ANSWER (for reference):
{expected_output}

ASSISTANT'S ACTUAL RESPONSE:
{output}

EVALUATION CRITERIA:
- Does the response address all aspects of the question?
- Are all important points covered?
- Is the answer comprehensive without being verbose?

Provide a score from 0 to 1:
- 1.0: Complete - all aspects thoroughly addressed
- 0.8-0.9: Very complete - minor aspects could be expanded
- 0.6-0.7: Mostly complete - some aspects missing
- 0.4-0.5: Partially complete - significant gaps
- 0.2-0.3: Incomplete - many aspects not addressed
- 0.0-0.1: Very incomplete - most aspects missing

Respond in this exact format:
SCORE: [your score as a number between 0 and 1]
REASONING: [2-3 sentences explaining your score]"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": evaluation_prompt}],
            temperature=0.0
        )

        result = response.choices[0].message.content

        # Parse the response
        score_line = [line for line in result.split("\n") if line.startswith("SCORE:")][0]
        reasoning_line = [line for line in result.split("\n") if line.startswith("REASONING:")][0]

        score = float(score_line.replace("SCORE:", "").strip())
        reasoning = reasoning_line.replace("REASONING:", "").strip()

        return Evaluation(
            name="completeness_score",
            value=score,
            comment=reasoning
        )

    except Exception as e:
        return Evaluation(
            name="completeness_score",
            value=0.0,
            comment=f"Error during evaluation: {str(e)}"
        )
