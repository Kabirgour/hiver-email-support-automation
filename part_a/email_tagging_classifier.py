"""
Part A: Email Tagging Mini-System
Customer-isolated LLM-based email classifier with pattern/anti-pattern support
"""

import pandas as pd
import json
import os
from typing import Dict, List, Tuple
from collections import defaultdict
import re


class CustomerIsolatedTagClassifier:
    """
    LLM prompt-based classifier ensuring customer isolation.
    Tags from one customer never leak into another customer's predictions.
    """
    
    def __init__(self):
        # Store customer-specific tag vocabularies
        self.customer_tags = defaultdict(set)
        self.customer_patterns = defaultdict(dict)
        self.customer_anti_patterns = defaultdict(list)
        
    def train(self, df: pd.DataFrame):
        """
        Extract customer-specific tag vocabularies and patterns from training data.
        Ensures complete customer isolation.
        """
        for customer_id in df['customer_id'].unique():
            customer_data = df[df['customer_id'] == customer_id]
            
            # Store valid tags for this customer
            self.customer_tags[customer_id] = set(customer_data['tag'].unique())
            
            # Learn patterns for each tag
            for tag in self.customer_tags[customer_id]:
                tag_emails = customer_data[customer_data['tag'] == tag]
                self.customer_patterns[customer_id][tag] = {
                    'keywords': self._extract_keywords(tag_emails),
                    'examples': tag_emails[['subject', 'body']].head(3).to_dict('records')
                }
        
        # Identify anti-patterns (common misclassifications)
        self._identify_anti_patterns(df)
    
    def _extract_keywords(self, emails: pd.DataFrame) -> List[str]:
        """Extract common keywords from tagged emails"""
        text = ' '.join(emails['subject'] + ' ' + emails['body'])
        text = text.lower()
        
        # Extract meaningful words (filtering common words)
        stop_words = {'the', 'a', 'an', 'is', 'are', 'we', 'our', 'to', 'for', 'and', 'but', 'or'}
        words = re.findall(r'\b\w+\b', text)
        keywords = [w for w in words if w not in stop_words and len(w) > 3]
        
        # Count frequency
        word_freq = defaultdict(int)
        for word in keywords:
            word_freq[word] += 1
        
        # Return top keywords
        return sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:10]
    
    def _identify_anti_patterns(self, df: pd.DataFrame):
        """
        Identify anti-patterns: words that commonly mislead classification.
        Example: "billing" in subject might not always mean billing tag.
        """
        for customer_id in df['customer_id'].unique():
            customer_data = df[df['customer_id'] == customer_id]
            
            # Find words that appear in multiple tag categories
            word_tag_map = defaultdict(set)
            for _, row in customer_data.iterrows():
                text = (row['subject'] + ' ' + row['body']).lower()
                words = set(re.findall(r'\b\w+\b', text))
                for word in words:
                    if len(word) > 3:
                        word_tag_map[word].add(row['tag'])
            
            # Anti-patterns are ambiguous words appearing in 3+ different tags
            anti_patterns = []
            for word, tags in word_tag_map.items():
                if len(tags) >= 3:
                    anti_patterns.append({
                        'word': word,
                        'appears_in_tags': list(tags),
                        'warning': f'Ambiguous keyword - appears in {len(tags)} categories'
                    })
            
            self.customer_anti_patterns[customer_id] = anti_patterns
    
    def _generate_classification_prompt(self, email: Dict, customer_id: str) -> str:
        """
        Generate LLM prompt for classification with customer-specific context.
        Only includes tags valid for this specific customer.
        """
        # Get valid tags for this customer only
        valid_tags = list(self.customer_tags[customer_id])
        
        # Build tag descriptions with examples
        tag_descriptions = []
        for tag in valid_tags:
            if tag in self.customer_patterns[customer_id]:
                pattern_info = self.customer_patterns[customer_id][tag]
                keywords = [k[0] for k in pattern_info['keywords'][:5]]
                tag_descriptions.append(
                    f"- {tag}: Common keywords: {', '.join(keywords)}"
                )
        
        # Anti-pattern warnings
        anti_pattern_warnings = ""
        if self.customer_anti_patterns[customer_id]:
            warnings = [ap['warning'] for ap in self.customer_anti_patterns[customer_id][:3]]
            anti_pattern_warnings = "\n\nWARNINGS:\n" + "\n".join(f"- {w}" for w in warnings)
        
        prompt = f"""You are an email classification assistant for Customer {customer_id}.

EMAIL TO CLASSIFY:
Subject: {email['subject']}
Body: {email['body']}

VALID TAGS (only these tags are allowed for this customer):
{chr(10).join(tag_descriptions)}

CLASSIFICATION RULES:
1. You MUST choose ONE tag from the valid tags list above
2. Consider both subject and body content
3. Look for specific keywords and patterns
4. Be aware of ambiguous terms that might mislead classification
{anti_pattern_warnings}

Analyze the email carefully and respond with:
1. Selected tag (must be from the valid tags list)
2. Confidence score (0.0 to 1.0)
3. Reasoning (2-3 sentences explaining your choice)

FORMAT YOUR RESPONSE AS:
Tag: [selected_tag]
Confidence: [0.0-1.0]
Reasoning: [your reasoning]
"""
        return prompt
    
    def predict(self, email: Dict, customer_id: str) -> Dict:
        """
        Predict tag for an email using LLM-based approach.
        Ensures only customer-specific tags are considered.
        """
        # Verify customer isolation
        if customer_id not in self.customer_tags:
            return {
                'tag': 'unknown',
                'confidence': 0.0,
                'reasoning': f'Customer {customer_id} not found in training data'
            }
        
        # Generate prompt
        prompt = self._generate_classification_prompt(email, customer_id)
        
        # Check if we should use LLM
        use_llm = os.getenv('USE_LLM', '0') == '1' and os.getenv('OPENAI_API_KEY')
        
        if use_llm:
            try:
                return self._llm_classification(email, customer_id, prompt)
            except Exception as e:
                print(f"LLM call failed: {e}, falling back to rule-based")
                # Fall through to rule-based
        
        # Rule-based fallback
        predicted_tag = self._rule_based_classification(email, customer_id)
        
        return {
            'tag': predicted_tag['tag'],
            'confidence': predicted_tag['confidence'],
            'reasoning': predicted_tag['reasoning'],
            'prompt': prompt  # Include prompt for evaluation
        }
    
    def _llm_classification(self, email: Dict, customer_id: str, prompt: str) -> Dict:
        """
        Use OpenAI LLM for classification.
        """
        from openai import OpenAI
        
        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an email classification assistant. Follow the instructions precisely."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        
        result_text = response.choices[0].message.content.strip()
        
        # Parse response
        tag_match = re.search(r'Tag:\s*([\w\-\_]+)', result_text, re.IGNORECASE)
        conf_match = re.search(r'Confidence:\s*([0-9\.]+)', result_text, re.IGNORECASE)
        reasoning_match = re.search(r'Reasoning:\s*(.+)', result_text, re.IGNORECASE | re.DOTALL)
        
        tag = tag_match.group(1) if tag_match else 'unknown'
        
        # Verify tag is in customer's valid tags
        if tag not in self.customer_tags.get(customer_id, set()):
            # Try to find closest match
            tag_lower = tag.lower()
            for valid_tag in self.customer_tags[customer_id]:
                if valid_tag.lower() == tag_lower:
                    tag = valid_tag
                    break
            else:
                tag = 'unknown'
        
        try:
            confidence = float(conf_match.group(1)) if conf_match else 0.5
            confidence = max(0.0, min(1.0, confidence))
        except:
            confidence = 0.5
        
        reasoning = reasoning_match.group(1).strip() if reasoning_match else "LLM classification"
        
        return {
            'tag': tag,
            'confidence': confidence,
            'reasoning': reasoning,
            'prompt': prompt,
            'llm_used': True
        }
    
    def _rule_based_classification(self, email: Dict, customer_id: str) -> Dict:
        """
        Rule-based classification as LLM simulation.
        Uses keyword matching with pattern/anti-pattern awareness.
        """
        text = (email['subject'] + ' ' + email['body']).lower()
        valid_tags = self.customer_tags[customer_id]
        
        # Score each tag based on keyword matches
        tag_scores = {}
        for tag in valid_tags:
            if tag in self.customer_patterns[customer_id]:
                keywords = self.customer_patterns[customer_id][tag]['keywords']
                score = 0
                matched_keywords = []
                
                for keyword, freq in keywords:
                    if keyword in text:
                        score += freq
                        matched_keywords.append(keyword)
                
                tag_scores[tag] = {
                    'score': score,
                    'matched_keywords': matched_keywords
                }
        
        # Find best match
        if tag_scores:
            best_tag = max(tag_scores.items(), key=lambda x: x[1]['score'])
            max_score = sum(item[1]['score'] for item in tag_scores.items())
            
            if best_tag[1]['score'] > 0:
                confidence = min(best_tag[1]['score'] / (max_score + 1), 1.0)
                return {
                    'tag': best_tag[0],
                    'confidence': confidence,
                    'reasoning': f"Matched keywords: {', '.join(best_tag[1]['matched_keywords'][:3])}"
                }
        
        # Fallback to first tag with low confidence
        fallback_tag = list(valid_tags)[0] if valid_tags else 'unknown'
        return {
            'tag': fallback_tag,
            'confidence': 0.3,
            'reasoning': 'No strong keyword matches found, using fallback'
        }
    
    def evaluate(self, test_df: pd.DataFrame) -> Dict:
        """
        Evaluate classifier on test data.
        Ensures customer isolation during evaluation.
        """
        results = []
        correct = 0
        total = 0
        
        for _, row in test_df.iterrows():
            email = {
                'subject': row['subject'],
                'body': row['body']
            }
            
            prediction = self.predict(email, row['customer_id'])
            is_correct = prediction['tag'] == row['tag']
            
            results.append({
                'email_id': row['email_id'],
                'customer_id': row['customer_id'],
                'true_tag': row['tag'],
                'predicted_tag': prediction['tag'],
                'confidence': prediction['confidence'],
                'correct': is_correct
            })
            
            if is_correct:
                correct += 1
            total += 1
        
        accuracy = correct / total if total > 0 else 0
        
        # Per-customer accuracy
        customer_accuracy = {}
        for customer_id in test_df['customer_id'].unique():
            customer_results = [r for r in results if r['customer_id'] == customer_id]
            customer_correct = sum(1 for r in customer_results if r['correct'])
            customer_accuracy[customer_id] = customer_correct / len(customer_results)
        
        return {
            'overall_accuracy': accuracy,
            'customer_accuracy': customer_accuracy,
            'total_predictions': total,
            'correct_predictions': correct,
            'detailed_results': results
        }


def main():
    """Run the email tagging classifier on small and large datasets"""
    
    print("=" * 80)
    print("PART A: EMAIL TAGGING MINI-SYSTEM")
    print("=" * 80)
    
    # Load datasets
    small_df = pd.read_csv('../data/small_dataset.csv')
    large_df = pd.read_csv('../data/large_dataset.csv')
    
    print("\n[1] SMALL DATASET EVALUATION")
    print("-" * 80)
    
    # Train on small dataset
    classifier_small = CustomerIsolatedTagClassifier()
    classifier_small.train(small_df)
    
    print(f"\nTrained on {len(small_df)} emails from {small_df['customer_id'].nunique()} customers")
    print("\nCustomer-specific tag vocabularies:")
    for customer_id, tags in classifier_small.customer_tags.items():
        print(f"  {customer_id}: {sorted(tags)}")
    
    # Evaluate on same data (demonstration)
    eval_results_small = classifier_small.evaluate(small_df)
    print(f"\nOverall Accuracy: {eval_results_small['overall_accuracy']:.2%}")
    print("\nPer-Customer Accuracy:")
    for customer_id, acc in eval_results_small['customer_accuracy'].items():
        print(f"  {customer_id}: {acc:.2%}")
    
    print("\n[2] LARGE DATASET EVALUATION")
    print("-" * 80)
    
    # Train on large dataset
    classifier_large = CustomerIsolatedTagClassifier()
    classifier_large.train(large_df)
    
    print(f"\nTrained on {len(large_df)} emails from {large_df['customer_id'].nunique()} customers")
    print("\nCustomer-specific tag vocabularies:")
    for customer_id, tags in sorted(classifier_large.customer_tags.items()):
        print(f"  {customer_id}: {len(tags)} unique tags")
    
    # Use 80-20 split for evaluation
    train_size = int(0.8 * len(large_df))
    train_df = large_df.iloc[:train_size]
    test_df = large_df.iloc[train_size:]
    
    classifier_large.train(train_df)
    eval_results_large = classifier_large.evaluate(test_df)
    
    print(f"\nTrain set: {len(train_df)} emails")
    print(f"Test set: {len(test_df)} emails")
    print(f"\nOverall Accuracy: {eval_results_large['overall_accuracy']:.2%}")
    print("\nPer-Customer Accuracy:")
    for customer_id, acc in sorted(eval_results_large['customer_accuracy'].items()):
        print(f"  {customer_id}: {acc:.2%}")
    
    print("\n[3] CUSTOMER ISOLATION VERIFICATION")
    print("-" * 80)
    
    # Test customer isolation
    print("\nVerifying customer isolation...")
    test_email = {
        'subject': 'Billing issue',
        'body': 'We have a billing problem with our account'
    }
    
    for customer_id in ['CUST_A', 'CUST_B', 'CUST_C']:
        if customer_id in classifier_large.customer_tags:
            prediction = classifier_large.predict(test_email, customer_id)
            print(f"\n{customer_id}:")
            print(f"  Valid tags: {sorted(classifier_large.customer_tags[customer_id])[:5]}...")
            print(f"  Predicted: {prediction['tag']} (confidence: {prediction['confidence']:.2f})")
    
    print("\n[4] ANTI-PATTERNS IDENTIFIED")
    print("-" * 80)
    
    for customer_id in sorted(classifier_large.customer_anti_patterns.keys())[:3]:
        if classifier_large.customer_anti_patterns[customer_id]:
            print(f"\n{customer_id} anti-patterns:")
            for ap in classifier_large.customer_anti_patterns[customer_id][:3]:
                print(f"  - '{ap['word']}': appears in {len(ap['appears_in_tags'])} different tags")
    
    print("\n[5] EXAMPLE PREDICTIONS")
    print("-" * 80)
    
    # Show some example predictions
    for i, row in test_df.head(5).iterrows():
        email = {'subject': row['subject'], 'body': row['body']}
        prediction = classifier_large.predict(email, row['customer_id'])
        
        correct_mark = "[CORRECT]" if prediction['tag'] == row['tag'] else "[WRONG]"
        print(f"\n{correct_mark} Email #{row['email_id']} ({row['customer_id']})")
        print(f"  Subject: {row['subject'][:60]}...")
        print(f"  True tag: {row['tag']}")
        print(f"  Predicted: {prediction['tag']} (confidence: {prediction['confidence']:.2f})")
        print(f"  Reasoning: {prediction['reasoning']}")
    
    # Save results
    with open('evaluation_results.json', 'w') as f:
        json.dump({
            'small_dataset': {
                'accuracy': eval_results_small['overall_accuracy'],
                'customer_accuracy': eval_results_small['customer_accuracy']
            },
            'large_dataset': {
                'accuracy': eval_results_large['overall_accuracy'],
                'customer_accuracy': eval_results_large['customer_accuracy']
            }
        }, f, indent=2)
    
    print("\n" + "=" * 80)
    print("Results saved to evaluation_results.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
