from langchain_community.tools import DuckDuckGoSearchRun

'''
Built-in Tools
'''
# Searching Tool
search = DuckDuckGoSearchRun()
output = search.invoke('when is the psl happening in 2026')
print(output)

# 