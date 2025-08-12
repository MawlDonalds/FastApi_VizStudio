from langchain_core.callbacks import BaseCallbackHandler
import re

class SQLCaptureCallback(BaseCallbackHandler):
    def __init__(self):
        self.sql_query = None
        self.logs = []
        self.all_queries = []
        self.raw_data = []

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.logs.append(f"=== TOOL START ===")
        self.logs.append(f"Serialized: {serialized}")
        self.logs.append(f"Input type: {type(input_str)}")
        self.logs.append(f"Input content: {input_str}")
        self.raw_data.append(('tool_start', serialized, input_str))
        
        query_found = self._extract_query_from_data(input_str)
        if query_found:
            self.logs.append(f"✓ Query found in tool_start: {query_found}")

    def on_tool_end(self, output, **kwargs):
        self.logs.append(f"=== TOOL END ===")
        self.logs.append(f"Output type: {type(output)}")
        self.logs.append(f"Output content: {output}")
        self.raw_data.append(('tool_end', output))
        
        query_found = self._extract_query_from_data(output)
        if query_found:
            self.logs.append(f"✓ Query found in tool_end: {query_found}")

    def on_agent_action(self, action, **kwargs):
        self.logs.append(f"=== AGENT ACTION ===")
        self.logs.append(f"Action: {action}")
        self.logs.append(f"Action type: {type(action)}")
        
        if hasattr(action, 'tool'):
            self.logs.append(f"Tool: {action.tool}")
        if hasattr(action, 'tool_input'):
            self.logs.append(f"Tool input type: {type(action.tool_input)}")
            self.logs.append(f"Tool input: {action.tool_input}")
            
            query_found = self._extract_query_from_data(action.tool_input)
            if query_found:
                self.logs.append(f"✓ Query found in agent_action: {query_found}")
        
        self.raw_data.append(('agent_action', action))

    def on_agent_end(self, output, **kwargs):
        self.logs.append(f"=== AGENT END ===")
        self.logs.append(f"Output: {output}")
        self.raw_data.append(('agent_end', output))

    def on_text(self, text, **kwargs):
        self.logs.append(f"=== TEXT CALLBACK ===")
        self.logs.append(f"Text: {text}")
        self.raw_data.append(('text', text))
        
        query_found = self._extract_query_from_data(text)
        if query_found:
            self.logs.append(f"✓ Query found in text: {query_found}")

    def on_chain_start(self, serialized, inputs, **kwargs):
        self.logs.append(f"=== CHAIN START ===")
        self.logs.append(f"Serialized: {serialized}")
        self.logs.append(f"Inputs: {inputs}")
        self.raw_data.append(('chain_start', serialized, inputs))

    def on_chain_end(self, outputs, **kwargs):
        self.logs.append(f"=== CHAIN END ===")
        self.logs.append(f"Outputs: {outputs}")
        self.raw_data.append(('chain_end', outputs))

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.logs.append(f"=== LLM START ===")
        self.logs.append(f"Prompts: {prompts}")
        self.raw_data.append(('llm_start', serialized, prompts))

    def on_llm_end(self, response, **kwargs):
        self.logs.append(f"=== LLM END ===")
        self.logs.append(f"Response: {response}")
        self.raw_data.append(('llm_end', response))
        
        if hasattr(response, 'generations'):
            for gen in response.generations:
                for g in gen:
                    if hasattr(g, 'text'):
                        query_found = self._extract_query_from_data(g.text)
                        if query_found:
                            self.logs.append(f"✓ Query found in llm_end: {query_found}")

    def _extract_query_from_data(self, data):
        queries_found = []
        
        if isinstance(data, dict):
            for key in ['query', 'sql', 'statement', 'command']:
                if key in data:
                    query = data[key]
                    if self._is_select_query(query):
                        queries_found.append(query)
                        self.sql_query = query
                        self.all_queries.append(query)
        
        elif isinstance(data, str):
            if self._is_select_query(data):
                queries_found.append(data)
                self.sql_query = data
                self.all_queries.append(data)
            
            patterns = [
                r'```sql\s*(.*?)\s*```',
                r'```\s*(SELECT.*?)\s*```',
                r'Query:\s*(SELECT.*?)(?=\n|$)',
                r'(SELECT\s+.*?FROM\s+.*?)(?=\n\n|\n(?=[A-Z])|$)',
                r'(SELECT\s+.*?FROM\s+\w+(?:\s+WHERE\s+.*?)?(?:\s+GROUP\s+BY\s+.*?)?(?:\s+ORDER\s+BY\s+.*?)?(?:\s+LIMIT\s+\d+)?)',
            ]
            
            for pattern in patterns:
                matches = re.findall(pattern, data, re.DOTALL | re.IGNORECASE)
                for match in matches:
                    if isinstance(match, tuple):
                        match = match[0]
                    match = match.strip()
                    if self._is_select_query(match):
                        queries_found.append(match)
                        self.sql_query = match
                        self.all_queries.append(match)
        
        return queries_found[0] if queries_found else None

    def _is_select_query(self, text):
        if not isinstance(text, str) or len(text.strip()) < 10:
            return False
        
        text_upper = text.upper()
        return ("SELECT" in text_upper and
                "FROM" in text_upper and
                len(text.strip()) > 15)

    def get_sql_query(self):
        return self.sql_query

    def get_all_queries(self):
        return list(set(self.all_queries))

    def get_logs(self):
        return "\n".join(self.logs)
    
    def get_raw_data(self):
        return self.raw_data