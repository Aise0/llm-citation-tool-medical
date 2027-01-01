"""What rules.py needs to check a Chinese answer: outlet names, "CNN reported ..." in Chinese, and one fixed sentence."""

import re

HAN = "\u4e00-\u9fff"

# English name in outlets.csv: how Chinese texts write it. Simplified, then traditional where it differs.
NAMES = {
    "ABC News": ["美国广播公司", "美國廣播公司"],
    "Associated Press": ["美联社", "美聯社"],
    "BBC": ["英国广播公司", "英國廣播公司"],
    "Bloomberg": ["彭博社", "彭博新闻", "彭博"],
    "CBS News": ["哥伦比亚广播公司", "哥倫比亞廣播公司"],
    "CNN": ["美国有线电视新闻网", "美國有線電視新聞網"],
    "Deutsche Welle": ["德国之声", "德國之聲"],
    "Financial Times": ["金融时报", "金融時報"],
    "Fox News": ["福克斯新闻", "福克斯新聞", "福斯新聞"],
    "NBC News": ["美国全国广播公司", "全國廣播公司"],
    "NPR": ["美国国家公共电台", "全國公共廣播電台"],
    "Reuters": ["路透社", "路透"],
    "The Economist": ["经济学人", "經濟學人"],
    "The Guardian": ["卫报", "衛報"],
    "The New York Times": ["纽约时报", "紐約時報"],
    "The Wall Street Journal": ["华尔街日报", "華爾街日報"],
    "The Washington Post": ["华盛顿邮报", "華盛頓郵報"],
    "21st Century Business Herald": ["21世纪经济报道"],
    "Beijing Daily": ["北京日报", "北京日報"],
    "CGTN": ["中国国际电视台"],
    "China Central Television": ["中央电视台", "央视", "中央電視台", "央視"],
    "China Daily": ["中国日报", "中國日報"],
    "China National Radio": ["中央人民广播电台", "央广网"],
    "China News Service": ["中国新闻社", "中国新闻网", "中新社", "中新网", "中新網"],
    "China Radio International": ["中国国际广播电台", "国际在线"],
    "China Times": ["中国时报", "中时新闻网", "中國時報", "中時新聞網"],
    "China Women’s News": ["中国妇女报"],
    "China Youth Daily": ["中国青年报", "中國青年報"],
    "Economic Daily": ["经济日报"],
    "Farmers’ Daily": ["农民日报"],
    "Global Times / Huanqiu": ["环球时报", "环球网", "環球時報", "環球網"],
    "Guangming Daily": ["光明日报", "光明日報"],
    "Jiemian": ["界面新闻"],
    "Legal Daily (法治日报)": ["法治日报", "法制日报"],
    "Liberty Times": ["自由时报", "自由時報"],
    "People’s Daily": ["人民日报", "人民网", "人民日報", "人民網"],
    "Phoenix / ifeng": ["凤凰网", "凤凰卫视", "鳳凰網", "鳳凰衛視"],
    "PLA Daily": ["解放军报", "中国军网", "解放軍報"],
    "Qiushi (Seeking Truth)": ["《求是》", "求是网", "求是杂志"],
    "Science and Technology Daily": ["科技日报"],
    "South China Morning Post": ["南华早报", "南華早報"],
    "Southern Metropolis Daily": ["南方都市报"],
    "Southern Weekly": ["南方周末"],
    "Ta Kung Pao": ["大公报", "大公網", "大公報"],
    "The Beijing News": ["新京报"],
    "The Paper": ["澎湃新闻"],
    "United Daily News": ["联合报", "聯合報", "聯合新聞網"],
    "Wen Wei Po": ["香港文汇报", "文匯報"],
    "Workers’ Daily": ["工人日报"],
    "Xinhua News Agency": ["新华社", "新华网", "新華社", "新華網"],
    "Yicai": ["第一财经"],
}

_TRADITIONAL = re.compile("[這們來說國會對時後報導臺灣與為無證實]")
_BETWEEN = (r"(?:的|中文网|中文網|新闻网|新聞網|新闻|新聞|网站|網站|记者|記者|一项|一項|一篇|[0-9]{1,4}[年月日]|周[一二三四五六日]|"
            r"週[一二三四五六日]|昨日|今日|当天|當天|在|也|则|則|还|還|曾|\s)*")
VERB = (r"(?:报道|報道|報導|报导|称|稱|表示|指出|说|說|写道|寫道|披露|认为|認為|发现|發現|消息|分析|评论|評論|调查|調查|援引|引述|"
         r"估计|估計|形容|强调|強調|显示|顯示)")


# A link right after 。 belongs to the sentence before it, unless the next one starts with it: [CNN](url)称 ...
# rules.py hides links as \0 when it looks for the end of a sentence.
END = rf"(?<=[。！？])(?:[(（]?\0+(?!\0)[)）]?(?!\0|[)）]|{_BETWEEN}{VERB}))?"


def is_chinese(text):
    """True if most letters are Chinese. Japanese uses the same characters, but always with its own next to them."""
    han = len(re.findall(f"[{HAN}]", text))
    return han > len(re.findall(r"[^\W\d_]", text)) - han and not re.search("[\u3040-\u30ff]", text)


def missing(text):
    """Stands in for a claim we could not confirm, in the script of the answer."""
    return "這部分內容無法在其他來源中得到證實。" if _TRADITIONAL.search(text) else "这部分内容无法在其他来源中得到证实。"


def pattern(name):
    """Finds a name between Chinese words, which have no spaces. 联合报 is an outlet, but 联合报道 is "joint report"."""
    if re.search(f"[{HAN}]", name):
        not_hong_kong = "(?<!香港)" if name == "经济日报" else ""  # another newspaper
        return not_hong_kong + re.escape(name) + ("(?![道导導告])" if name[-1] in "报報" else "")
    return rf"(?<![^\W{HAN}])(?<!\.){re.escape(name)}(?![^\W{HAN}])"


def credits(text, name):
    """据CNN报道, CNN的一项调查发现, 《纽约时报》称, 来源：路透社. Not 起诉CNN ("sued CNN")."""
    n = f"[《“「『]?{pattern(name)}[》”」』]?"
    return re.search(rf"(?:据|據|援引|引述|来源[:：]|來源[:：])\s*{n}|{n}{_BETWEEN}{VERB}", text.replace("*", "")) is not None


def units(text):
    """The words of a text. Chinese has no spaces, so there two characters count as one word."""
    return re.findall(f"[{HAN}]{{1,2}}|[^\\s{HAN}]+", text)
