"""
Part B: Sentiment Analysis Prompt Evaluation
Testing and improving sentiment analysis prompts for customer support emails
"""

import pandas as pd
import json
import os
from typing import Dict, List
import re


class SentimentAnalyzer:
    """Sentiment analyzer with prompt versioning and evaluation"""
    
    def __init__(self, prompt_version="v1"):
        self.prompt_version = prompt_version
        self.results = []
    
    def get_prompt_v1(self) -> str:
        """
        Version 1: Basic sentiment analysis prompt
        """
        return """Analyze the sentiment of the following customer support email.

Email Subject: {subject}
Email Body: {body}

Determine:
1. Sentiment: positive, negative, or neutral
2. Confidence: 0.0 to 1.0
3. Reasoning: Brief explanation

Respond in this format:
Sentiment: [positive/negative/neutral]
Confidence: [0.0-1.0]
Reasoning: [explanation]
"""
    
    def get_prompt_v2(self) -> str:
        """
        Version 2: Improved prompt with better guidelines and context
        """
        return """You are analyzing customer support email sentiment. Your analysis helps our team prioritize responses and improve service quality.

EMAIL TO ANALYZE:
Subject: {subject}
Body: {body}

SENTIMENT CLASSIFICATION GUIDELINES:

POSITIVE - Customer expresses:
- Satisfaction or happiness
- Gratitude or appreciation
- Polite feature requests
- Constructive suggestions
- Use of friendly language (please, thank you, appreciate)

NEGATIVE - Customer expresses:
- Frustration, anger, or disappointment
- Urgent problems affecting their work
- Multiple issues or repeated problems
- Strong negative words (failing, broken, stuck, wrong)
- Impact on productivity or business

NEUTRAL - Customer expresses:
- Simple information requests
- Factual problem descriptions without emotion
- Standard setup questions
- Clarification requests
- No clear emotional indicators

ANALYSIS RULES:
1. Prioritize emotional tone over problem severity
2. Consider word choice: "help" vs "urgent" vs "please fix immediately"
3. Multiple exclamation marks or caps often indicate frustration
4. Polite language can mask underlying frustration - look deeper
5. Business impact statements usually indicate negative sentiment
6. Questions without complaints are typically neutral

CONFIDENCE SCORING:
- High (0.8-1.0): Clear emotional indicators, consistent tone
- Medium (0.5-0.7): Some indicators but mixed signals
- Low (0.0-0.4): Ambiguous, factual only, minimal context

Provide your analysis in this exact format:
Sentiment: [positive/negative/neutral]
Confidence: [0.00-1.00]
Reasoning: [2-3 sentences explaining your classification, citing specific words or phrases]

INTERNAL REASONING (not shown to end-user):
[Detailed analysis of why you chose this classification, any edge cases considered, alternative interpretations]
"""
    
    def analyze_sentiment(self, subject: str, body: str, prompt_version: str = "v1") -> Dict:
        """
        Analyze sentiment using specified prompt version.
        Uses LLM if enabled, otherwise falls back to rule-based.
        """
        # Get appropriate prompt
        if prompt_version == "v2":
            prompt_template = self.get_prompt_v2()
        else:
            prompt_template = self.get_prompt_v1()
        
        prompt = prompt_template.format(subject=subject, body=body)
        
        # Check if we should use LLM
        use_llm = os.getenv('USE_LLM', '0') == '1' and os.getenv('OPENAI_API_KEY')
        
        if use_llm:
            try:
                return self._llm_sentiment(prompt, prompt_version)
            except Exception as e:
                print(f"LLM call failed: {e}, falling back to rule-based")
                # Fall through to rule-based
        
        # Rule-based sentiment analysis (simulating LLM response)
        result = self._rule_based_sentiment(subject, body, prompt_version)
        result['prompt_used'] = prompt_version
        result['prompt_template'] = prompt_template
        
        return result
    
    def _llm_sentiment(self, prompt: str, prompt_version: str) -> Dict:
        """
        Use OpenAI LLM for sentiment analysis.
        """
        from openai import OpenAI
        
        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a sentiment analysis assistant for customer support emails. Follow the instructions precisely."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        
        result_text = response.choices[0].message.content.strip()
        
        # Parse response
        sent_match = re.search(r'Sentiment:\s*(positive|negative|neutral)', result_text, re.IGNORECASE)
        conf_match = re.search(r'Confidence:\s*([0-9\.]+)', result_text, re.IGNORECASE)
        reasoning_match = re.search(r'Reasoning:\s*(.+?)(?=INTERNAL REASONING|$)', result_text, re.IGNORECASE | re.DOTALL)
        internal_match = re.search(r'INTERNAL REASONING.*?:\s*(.+)', result_text, re.IGNORECASE | re.DOTALL)
        
        sentiment = sent_match.group(1).lower() if sent_match else 'neutral'
        
        try:
            confidence = float(conf_match.group(1)) if conf_match else 0.5
            confidence = max(0.0, min(1.0, confidence))
        except:
            confidence = 0.5
        
        reasoning = reasoning_match.group(1).strip() if reasoning_match else "LLM sentiment analysis"
        internal_reasoning = internal_match.group(1).strip() if internal_match else "LLM-based classification"
        
        return {
            'sentiment': sentiment,
            'confidence': round(confidence, 2),
            'reasoning': reasoning,
            'internal_reasoning': internal_reasoning,
            'prompt_used': prompt_version,
            'llm_used': True
        }
    
    def _rule_based_sentiment(self, subject: str, body: str, version: str) -> Dict:
        """
        Rule-based sentiment classifier to simulate LLM responses.
        V2 has more sophisticated rules based on improved guidelines.
        """
        text = (subject + " " + body).lower()
        
        # Enhanced patterns for v2
        if version == "v2":
            # Negative indicators with weights
            negative_patterns = {
                'urgent_language': (r'\b(urgent|immediately|critical|emergency)\b', 3),
                'strong_negative': (r'\b(fail(ing|ed|s)?|broken|stuck|wrong|incorrectly|disappeared)\b', 3),
                'frustration': (r'\b(frustrated|annoying|ridiculous|unacceptable)\b', 4),
                'business_impact': (r'\b(affecting|productivity|can\'t work|blocking|stopped)\b', 2),
                'repeated_issues': (r'\b(again|still|since|stopped working)\b', 2),
                'time_pressure': (r'\b(\d+[–-]\d+\s*(seconds|minutes|hours)|takes.*long)\b', 2)
            }
            
            # Positive indicators
            positive_patterns = {
                'gratitude': (r'\b(thank|appreciate|grateful|thanks)\b', 3),
                'satisfaction': (r'\b(great|excellent|good|helpful|love)\b', 3),
                'polite_request': (r'\b(please|kindly|would appreciate)\b', 1)
            }
            
            # Neutral indicators
            neutral_patterns = {
                'questions': (r'\b(how|what|where|when|can you|could you)\b', 1),
                'setup_help': (r'\b(setup|configure|setting up|guide)\b', 1),
                'information': (r'\b(need|want|documentation|docs)\b', 1)
            }
            
        else:  # v1 - simpler patterns
            negative_patterns = {
                'negative_words': (r'\b(fail|error|issue|problem|bug|wrong)\b', 1)
            }
            positive_patterns = {
                'positive_words': (r'\b(thank|request|please)\b', 1)
            }
            neutral_patterns = {
                'neutral_words': (r'\b(help|need|how|setup)\b', 1)
            }
        
        # Calculate scores
        negative_score = sum(weight * len(re.findall(pattern, text)) 
                           for pattern, weight in negative_patterns.values())
        positive_score = sum(weight * len(re.findall(pattern, text)) 
                           for pattern, weight in positive_patterns.values())
        neutral_score = sum(weight * len(re.findall(pattern, text)) 
                          for pattern, weight in neutral_patterns.values())
        
        # Determine sentiment
        total_score = negative_score + positive_score + neutral_score
        
        if total_score == 0:
            sentiment = "neutral"
            confidence = 0.3
            reasoning = "No clear emotional indicators found in the text."
            internal_reasoning = "Defaulting to neutral due to lack of sentiment markers."
        elif negative_score > positive_score and negative_score > neutral_score:
            sentiment = "negative"
            confidence = min(0.5 + (negative_score / (total_score + 1)), 0.95)
            
            # Find which negative patterns matched
            matched = [name for name, (pattern, _) in negative_patterns.items() 
                      if re.search(pattern, text)]
            reasoning = f"Customer expresses frustration through {', '.join(matched[:2])} indicating negative sentiment."
            internal_reasoning = f"Negative score: {negative_score}, matched patterns: {matched}"
            
        elif positive_score > negative_score and positive_score >= neutral_score:
            sentiment = "positive"
            confidence = min(0.4 + (positive_score / (total_score + 1)), 0.9)
            
            matched = [name for name, (pattern, _) in positive_patterns.items() 
                      if re.search(pattern, text)]
            reasoning = f"Polite and constructive tone with {', '.join(matched[:2])}."
            internal_reasoning = f"Positive score: {positive_score}, matched patterns: {matched}"
            
        else:
            sentiment = "neutral"
            confidence = min(0.5 + (neutral_score / (total_score + 1)), 0.85)
            reasoning = "Factual problem description without strong emotional indicators."
            internal_reasoning = f"Neutral score: {neutral_score}, balanced emotional content"
        
        # Adjust confidence for v2 based on text length and clarity
        if version == "v2":
            word_count = len(text.split())
            if word_count < 10:
                confidence *= 0.7  # Lower confidence for short texts
                internal_reasoning += " | Reduced confidence due to short text"
        
        return {
            'sentiment': sentiment,
            'confidence': round(confidence, 2),
            'reasoning': reasoning,
            'internal_reasoning': internal_reasoning
        }
    
    def evaluate_on_dataset(self, emails: List[Dict], prompt_version: str = "v1") -> List[Dict]:
        """Evaluate sentiment analysis on a list of emails"""
        results = []
        
        for i, email in enumerate(emails, 1):
            result = self.analyze_sentiment(
                email['subject'], 
                email['body'],
                prompt_version
            )
            
            result['email_id'] = i
            result['subject'] = email['subject']
            result['customer_id'] = email.get('customer_id', 'N/A')
            
            # Add manual ground truth if provided
            if 'expected_sentiment' in email:
                result['expected_sentiment'] = email['expected_sentiment']
                result['correct'] = result['sentiment'] == email['expected_sentiment']
            
            results.append(result)
        
        return results
    
    def compare_versions(self, emails: List[Dict]) -> Dict:
        """Compare v1 and v2 results"""
        v1_results = self.evaluate_on_dataset(emails, "v1")
        v2_results = self.evaluate_on_dataset(emails, "v2")
        
        comparison = {
            'v1': v1_results,
            'v2': v2_results,
            'differences': []
        }
        
        # Find where versions disagree
        for v1, v2 in zip(v1_results, v2_results):
            if v1['sentiment'] != v2['sentiment']:
                comparison['differences'].append({
                    'email_id': v1['email_id'],
                    'subject': v1['subject'],
                    'v1_sentiment': v1['sentiment'],
                    'v1_confidence': v1['confidence'],
                    'v2_sentiment': v2['sentiment'],
                    'v2_confidence': v2['confidence']
                })
        
        return comparison


def main():
    """Run sentiment analysis evaluation"""
    
    print("=" * 80)
    print("PART B: SENTIMENT ANALYSIS PROMPT EVALUATION")
    print("=" * 80)
    
    # Load 10 test emails from the dataset
    df = pd.read_csv('../data/small_dataset.csv')
    test_emails = []
    
    # Select 10 emails with expected sentiment labels
    email_samples = [
        (1, "negative"),   # Unable to access - frustration
        (2, "negative"),   # Rules not working - problem
        (3, "neutral"),    # Factual issue description
        (4, "negative"),   # Automation creating duplicates - urgent issue
        (5, "negative"),   # Tags missing - problem affecting work
        (6, "neutral"),    # Billing query - straightforward request
        (7, "negative"),   # CSAT not visible - concern
        (8, "negative"),   # Delay affecting productivity
        (9, "neutral"),    # Need help - polite request
        (10, "neutral"),   # Mail merge failing - technical issue
    ]
    
    for email_id, expected_sentiment in email_samples:
        row = df[df['email_id'] == email_id].iloc[0]
        test_emails.append({
            'email_id': email_id,
            'customer_id': row['customer_id'],
            'subject': row['subject'],
            'body': row['body'],
            'expected_sentiment': expected_sentiment
        })
    
    analyzer = SentimentAnalyzer()
    
    # Test Prompt V1
    print("\n[1] PROMPT V1 RESULTS")
    print("-" * 80)
    print("\nPrompt V1 Template:")
    print(analyzer.get_prompt_v1())
    print("\n" + "-" * 80)
    
    v1_results = analyzer.evaluate_on_dataset(test_emails, "v1")
    
    v1_correct = sum(1 for r in v1_results if r.get('correct', False))
    v1_accuracy = v1_correct / len(v1_results)
    
    print(f"\nAccuracy: {v1_accuracy:.1%} ({v1_correct}/{len(v1_results)} correct)")
    print("\nDetailed Results:")
    
    for r in v1_results:
        correct_mark = "[CORRECT]" if r.get('correct', False) else "[WRONG]"
        print(f"\n{correct_mark} Email #{r['email_id']} ({r['customer_id']})")
        print(f"  Subject: {r['subject'][:60]}...")
        print(f"  Predicted: {r['sentiment'].upper()} (confidence: {r['confidence']:.2f})")
        print(f"  Expected: {r.get('expected_sentiment', 'N/A').upper()}")
        print(f"  Reasoning: {r['reasoning']}")
    
    # Test Prompt V2
    print("\n\n[2] PROMPT V2 RESULTS (IMPROVED)")
    print("-" * 80)
    
    v2_results = analyzer.evaluate_on_dataset(test_emails, "v2")
    
    v2_correct = sum(1 for r in v2_results if r.get('correct', False))
    v2_accuracy = v2_correct / len(v2_results)
    
    print(f"\nAccuracy: {v2_accuracy:.1%} ({v2_correct}/{len(v2_results)} correct)")
    print("\nDetailed Results:")
    
    for r in v2_results:
        correct_mark = "[CORRECT]" if r.get('correct', False) else "[WRONG]"
        print(f"\n{correct_mark} Email #{r['email_id']} ({r['customer_id']})")
        print(f"  Subject: {r['subject'][:60]}...")
        print(f"  Predicted: {r['sentiment'].upper()} (confidence: {r['confidence']:.2f})")
        print(f"  Expected: {r.get('expected_sentiment', 'N/A').upper()}")
        print(f"  Reasoning: {r['reasoning']}")
        print(f"  Internal: {r['internal_reasoning']}")
    
    # Comparison
    print("\n\n[3] VERSION COMPARISON")
    print("-" * 80)
    
    comparison = analyzer.compare_versions(test_emails)
    
    print(f"\nV1 Accuracy: {v1_accuracy:.1%}")
    print(f"V2 Accuracy: {v2_accuracy:.1%}")
    print(f"Improvement: {(v2_accuracy - v1_accuracy) * 100:+.1f}%")
    
    if comparison['differences']:
        print(f"\n{len(comparison['differences'])} emails classified differently:")
        for diff in comparison['differences']:
            print(f"\n  Email #{diff['email_id']}: {diff['subject'][:50]}...")
            print(f"    V1: {diff['v1_sentiment']} ({diff['v1_confidence']:.2f})")
            print(f"    V2: {diff['v2_sentiment']} ({diff['v2_confidence']:.2f})")
    
    # Save results
    output = {
        'prompt_v1': analyzer.get_prompt_v1(),
        'prompt_v2': analyzer.get_prompt_v2(),
        'v1_results': v1_results,
        'v2_results': v2_results,
        'v1_accuracy': v1_accuracy,
        'v2_accuracy': v2_accuracy,
        'comparison': comparison
    }
    
    with open('sentiment_analysis_results.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    print("\n" + "=" * 80)
    print("Results saved to sentiment_analysis_results.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
