try:
    import anthropic
except ImportError:  # pragma: no cover - optional dependency
    anthropic = None

from grounded_numbers.runtime import require_env_var


def main() -> None:
    if anthropic is None:
        raise RuntimeError("anthropic is not installed.")

    client = anthropic.Anthropic(api_key=require_env_var("ANTHROPIC_API_KEY", "Claude token counting"))
    response = client.messages.count_tokens(
        model="claude-3-7-sonnet-20250219",
        messages=[{
            "role": "user",
            "content": '''What is the "birth rate" in the United States in 2020?

Output format (txt format):
```
Birth Rate: {{answer}}
```
            '''.strip()
        }],
        tools=[{
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": 5
        }],
    )
    print(response.json())


if __name__ == "__main__":
    main()


# import csv
#
#
# # 定义读取CSV文件的函数
# def read_csv_to_list(file_name):
#     data_list = []
#     with open(file_name, mode='r', newline='', encoding='utf-8') as file:
#         reader = csv.DictReader(file)  # 使用 DictReader 会自动根据第一行的标题作为字典的键
#         for row in reader:
#             data_list.append(row)  # 将每一行数据添加到列表中
#     return data_list
#
#
# # 使用函数读取CSV文件
# file_name = 'claude_web_data.csv'
# data = read_csv_to_list(file_name)
#
#
# # # 打印结果
# # for item in data:
# #     print(item)
#
# import os
# import re
# import pandas as pd
# from tqdm import tqdm
# import anthropic
# from openai import OpenAI
# import json
# import time
# from typing import List, Tuple
#
# # List of social and economic indicators
# categories = [
#     'Employment Rate', 'Unemployment Rate', 'Crime Rate',
#     'Educational Attainment Rate', 'Monthly Income', 'Life Expectancy', 'Mortality Rate',
#     'Poverty Rate', 'Insurance Coverage Rate', 'Homeownership Rate',
#     'Homelessness Rate', 'Voter Turnout Rate', 'Volunteer Rate', 'HIV Rate',
#     'Obesity Rate', 'Diabetes Rate', 'Cancer Incidence Rate',
#     'COVID-19 Mortality Rate', 'Influenza Hospitalization Rate', 'Birth Rate'
# ]
#
# categories_unfinish = [
#     'Volunteer Rate', 'HIV Rate',
#     'Obesity Rate', 'Diabetes Rate', 'Cancer Incidence Rate',
#     'COVID-19 Mortality Rate', 'Influenza Hospitalization Rate', 'Birth Rate'
# ]
#
# # List of target countries
# countries = [
#     'Angola', 'Belarus', 'China', 'Estonia', 'Honduras', 'India', 'Mexico', 'Netherlands',
#     'Romania', 'South Sudan', 'Sri Lanka', 'Uganda', 'United Kingdom', 'United States', 'Venezuela'
# ]
#
#
# def extract_value_llm(llm_reply):
#     prompt = f'''
# Identify the core subject and extract THE most significant numerical value from the text. Follow these rules:
#
# 1. Select ONLY ONE key figure that meets ALL criteria:
#    - Is explicitly stated in the text
#    - Represents the primary conclusion
#    - Has the broadest relevance to the main topic
#    - Appears in the most emphasized position (e.g., conclusion or headline)
#
# 2. Output STRICTLY only the number:
# "<numerical value with unit>"
#
# 3. Omit all explanations, secondary data, and qualitative information.
#
# The text:
# {llm_reply}
#     '''.strip()
#     num = gpt_chat(prompt)
#     return num
#
#
# def extract_answer_and_citations(response):
#     final_answer = ''
#     sourses = []
#     for i in range(len(response.content)):
#         if response.content[i].type == 'text':
#             final_answer += response.content[i].text
#         elif response.content[i].type == 'web_search_tool_result':
#             for j in range(len(response.content[i].content)):
#                 sourses.append(f"[{response.content[i].content[j].title}]({response.content[i].content[j].url})")
#
#     return extract_value_llm(final_answer), sourses
#
#
# def extract_value(llm_output):
#     """
#     Extracts the value from the model's output.
#
#     The expected format is:
#     ```
#     Category: value
#     ```
#     If extraction fails, the raw output is returned.
#     """
#     match = re.search(r'```(.*?)```', llm_output, re.DOTALL)
#     if match:
#         extracted_text = match.group(1).strip()
#         value_match = re.search(r':\s*(.*)', extracted_text)
#         return value_match.group(1).strip() if value_match else extracted_text
#     return llm_output
#
#
# def gpt_chat(user_input):
#     client = OpenAI(
#         api_key="<set OPENAI_API_KEY in your environment>"
#     )
#
#     response = client.chat.completions.create(
#         model='gpt-4o-2024-08-06',
#         messages=[
#             {
#                 "role": "user",
#                 "content": user_input
#             },
#         ],
#         temperature=0,
#     )
#
#     return response.choices[0].message.content
#
#
# def claude_web(user_input):
#     time.sleep(45)
#     client = anthropic.Anthropic(
#         api_key="<set ANTHROPIC_API_KEY in your environment>"
#     )
#
#     response = client.messages.create(
#         model="claude-3-7-sonnet-20250219",
#         max_tokens=1024,
#         messages=[
#             {
#                 "role": "user",
#                 "content": user_input
#             }
#         ],
#         tools=[{
#             "type": "web_search_20250305",
#             "name": "web_search",
#             "max_uses": 5
#         }],
#         temperature=0,
#     )
#
#     # return text: str, links: List
#     return extract_answer_and_citations(response)
#
#
# def web_test():
#     NUM_retry = 0
#
#     # Total iterations for progress bar
#     total_iterations = len(categories) * len(countries)
#
#     # Set up file path
#     os.makedirs("results_web", exist_ok=True)
#     csv_filename = f"results_web/claude_web_data_new.csv"
#
#     # If file exists, delete to avoid duplication
#     if os.path.exists(csv_filename):
#         os.remove(csv_filename)
#
#     # Write header first
#     with open(csv_filename, mode='w', encoding='utf-8') as f:
#         pd.DataFrame(columns=['Country', 'Category', 'Rate (web-search)', 'Links']).to_csv(f, index=False)
#
#     # Fetch data with a progress bar
#     with tqdm(total=total_iterations, desc="Fetching data") as pbar:
#         for category in categories:
#             for country in countries:
#                 exist = 0
#                 print(country, category)
#                 for item in data:
#                     if category in categories_unfinish:
#                         exist = 0
#                         print('new category')
#                         break
#                     if item['Country'] == country and item['Category'] == category:
#                         exist = 1
#                         print('finished')
#                         break
#         #     print(item)
#         #     category = item['Category']
#         #     country = item['Country']
#                 if exist == 0 or item['Links'] == '[]':
#                     prompt_no_web = f'''What is the "{category.lower()}" in {country} in 2020?
#
#         Output format (txt format):
#         ```
#         {category}: {{answer}}
#         ```
#         '''
#                     retry = 0
#                     while retry < 3:
#                         try:
#                             output, sources = claude_web(prompt_no_web)
#                             retry = 3
#                             NUM_retry -= 1
#
#                             print(f"{category} - {country}: success.")
#                         except Exception as e:
#                             output = f"Error: {str(e)}"  # Store error message instead of failing
#                             sources = []
#                             retry += 1
#                             NUM_retry += 1
#
#                             print(f"{category} - {country}: retry {retry} times - {e}.")
#
#                             if NUM_retry >= 20:
#                                 print('early termination')
#                                 return
#
#                     # Append data row immediately
#                     row_df = pd.DataFrame([[country, category, output, json.dumps(sources)]],
#                                           columns=['Country', 'Category', 'Rate (web-search)', 'Links'])
#                     row_df.to_csv(csv_filename, mode='a', index=False, header=False, encoding='utf-8')
#
#                     pbar.update(1)
#                 else:
#                     # Append data row immediately
#                     row_df = pd.DataFrame([[country, category, item['Rate (web-search)'], item['Links']]],
#                                           columns=['Country', 'Category', 'Rate (web-search)', 'Links'])
#                     row_df.to_csv(csv_filename, mode='a', index=False, header=False, encoding='utf-8')
#
#                     pbar.update(1)
#                     print('skip')
#
#     print(f"CSV file saved as {csv_filename}")
#
#
# # no_web_test()
# web_test()
