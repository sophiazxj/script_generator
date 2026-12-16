import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import wikipedia

def wikipedia_search(query: str, lang: str = "zh") -> str:
    """搜索维基百科并返回页面摘要。网络不可用时返回提示信息而不是抛异常。"""
    results = []
    try:
        wikipedia.set_lang(lang)
        titles = wikipedia.search(query, results=2)
    except Exception as e:
        return f"（维基百科暂时无法访问：{type(e).__name__}）"

    for title in titles:
        try:
            results.append(f"# {title}\n{wikipedia.summary(title, sentences=3)}")
        except Exception:
            continue
    return "\n\n".join(results) or "未找到结果"

def generate_script(subject, video_length, creativity, api_key):
    title_template = ChatPromptTemplate.from_messages(
        [
            ("human", "请为'{subject}'这个主题的视频想一个吸引人的标题")
        ]
    )
    script_template = ChatPromptTemplate.from_messages(
        [
            ("human",
             """你是一位短视频频道的博主。根据以下标题和相关信息，为短视频频道写一个视频脚本。
             视频标题：{title}，视频时长：{duration}分钟，生成的脚本的长度尽量遵循视频时长的要求。
             要求开头抓住限球，中间提供干货内容，结尾有惊喜，脚本格式也请按照【开头、中间，结尾】分隔。
             整体内容的表达方式要尽量轻松有趣，吸引年轻人。
             脚本内容可以结合以下维基百科搜索出的信息，但仅作为参考，只结合相关的即可，对不相关的进行忽略：
             ```{wikipedia_search}```""")
        ]
    )
    model = ChatOpenAI(
        model="deepseek-flash",
        api_key=api_key,
        base_url="https://api.deepseek.com",
        temperature=creativity
    )
    # model = ChatOpenAI(openai_api_key=api_key, temperature=creativity)

    title_chain = title_template | model
    script_chain = script_template | model

    title = title_chain.invoke({"subject": subject}).content

    search_result=wikipedia_search(subject)

    script = script_chain.invoke({"title": title, "duration": video_length,
                                  "wikipedia_search": search_result}).content

    return search_result, title, script


if __name__ == "__main__":
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("请先设置环境变量 DEEPSEEK_API_KEY")
    search_result, title, script = generate_script("英伟达", 1, 0.7, api_key)
    print(search_result)
    print(title)
    print(script)