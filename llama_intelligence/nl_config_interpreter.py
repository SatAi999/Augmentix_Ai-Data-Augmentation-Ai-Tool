"""
Natural Language Config Interpreter

Converts natural language instructions to configuration.
"""

from typing import Dict, Any, Optional
import re


class NLConfigInterpreter:
    """
    Interprets natural language augmentation requests.
    
    Example: "Balance the dataset but don't aggressively change income"
    -> config parameters
    """
    
    def __init__(self, llm_client: Optional[Any] = None):
        self.llm_client = llm_client
    
    def interpret(self, nl_instruction: str) -> Dict[str, Any]:
        """
        Interpret natural language instruction.
        """
        
        config = {
            'balance_dataset': False,
            'protected_columns': [],
            'intensity': 0.2,
            'strategy': 'moderate'
        }
        
        instruction_lower = nl_instruction.lower()
        
        # Detect balance request
        if 'balance' in instruction_lower:
            config['balance_dataset'] = True
        
        # Detect protected columns
        protected_keywords = ['don\'t change', 'protect', 'preserve', 'don\'t touch']
        for keyword in protected_keywords:
            if keyword in instruction_lower:
                # Extract column names (simplified)
                words = instruction_lower.split()
                if 'income' in words:
                    config['protected_columns'].append('income')
                if 'age' in words:
                    config['protected_columns'].append('age')
        
        # Detect intensity
        if 'aggressive' in instruction_lower:
            config['intensity'] = 0.3
            config['strategy'] = 'aggressive'
        elif 'light' in instruction_lower or 'slight' in instruction_lower:
            config['intensity'] = 0.1
            config['strategy'] = 'conservative'
        
        return config


if __name__ == "__main__":
    interpreter = NLConfigInterpreter()
    
    instruction = "Balance the dataset but don't aggressively change income or age"
    config = interpreter.interpret(instruction)
    
    print("Interpreted config:", config)
