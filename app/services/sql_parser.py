import re

def brute_force_extract_sql(data, depth=0):
    """Recursively search for an SQL query in any data structure."""
    if depth > 10:  # Prevent infinite recursion
        return None
    
    if isinstance(data, str):
        # Check if this string is an SQL query
        if "SELECT" in data.upper() and "FROM" in data.upper() and len(data.strip()) > 15:
            return data.strip()
        
        # Try regex patterns
        patterns = [
            r'```sql\s*(.*?)\s*```',
            r'```\s*(SELECT.*?)\s*```',
            r'Query:\s*(SELECT.*?)(?=\n|$)',
            r'(SELECT\s+.*?FROM\s+.*?)(?=\n\n|\n(?=[A-Z])|$)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, data, re.DOTALL | re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    match = match[0]
                match = match.strip()
                if "SELECT" in match.upper() and "FROM" in match.upper():
                    return match
    
    elif isinstance(data, dict):
        for key, value in data.items():
            result = brute_force_extract_sql(value, depth + 1)
            if result:
                return result
    
    elif isinstance(data, (list, tuple)):
        for item in data:
            result = brute_force_extract_sql(item, depth + 1)
            if result:
                return result
    
    elif hasattr(data, '__dict__'):
        for attr_name in dir(data):
            if not attr_name.startswith('_'):
                try:
                    attr_value = getattr(data, attr_name)
                    result = brute_force_extract_sql(attr_value, depth + 1)
                    if result:
                        return result
                except:
                    pass
            
    return None

def clean_sql_query(sql_query: str) -> str:
    """Removes markdown backticks and 'sql' language specifier from a SQL query string."""
    return re.sub(r'^```sql\s*|\s*```$', '', sql_query, flags=re.MULTILINE | re.IGNORECASE).strip()