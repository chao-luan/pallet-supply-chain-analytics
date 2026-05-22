import os
import time
import random
import json
import pandas as pd
from playwright.sync_api import sync_playwright

COOKIE_FILE = "qcc_cookies.json"
RESULT_FILE = "company_info.csv"

# 常见浏览器 UA 列表
UA_LIST = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_0) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15"
]


def save_cookies(context):
    cookies = context.cookies()
    with open(COOKIE_FILE, "w", encoding="utf-8") as f:
        json.dump(cookies, f, ensure_ascii=False, indent=2)


def load_cookies(context):
    if os.path.exists(COOKIE_FILE):
        with open(COOKIE_FILE, "r", encoding="utf-8") as f:
            cookies = json.load(f)
        context.add_cookies(cookies)
        print("✅ 已加载上次的 cookies")
        return True
    return False


def simulate_human(page):
    """模拟人类操作：滚动、鼠标移动"""
    try:
        page.mouse.move(random.randint(100, 500), random.randint(100, 500))
        page.mouse.wheel(0, random.randint(200, 800))
        page.wait_for_timeout(random.randint(500, 1200))
    except:
        pass


def get_company_info(page, company_name):
    try:
        search_url = f"https://www.qcc.com/web/search?key={company_name}"
        page.goto(search_url, timeout=60000)

        # 如果跳到验证页，直接重试一次
        if "captcha" in page.url or "verify" in page.url:
            print(f"⚠️ {company_name} 遇到验证，等待 10 秒后重试")
            time.sleep(10)
            page.goto(search_url, timeout=60000)

        # 等待搜索结果
        first_result = page.wait_for_selector("a.title", timeout=15000)
        if not first_result:
            print(f"❌ 未找到 {company_name}")
            return None

        detail_url = first_result.get_attribute("href")
        page.goto(detail_url, timeout=60000)

        info = {"公司": company_name}

        # ========= 获取企查分 =========
        try:
            score_el = page.wait_for_selector("span.score-val", timeout=8000)
            score_val = score_el.inner_text().strip() if score_el else ""
        except:
            score_val = ""
        info["企查分"] = score_val if score_val else "暂无评分"

        return info

    except Exception as e:
        print(f"⚠️ 获取 {company_name} 出错: {e}")
        return None


def main():
    # need.csv 的公司名单
    df = pd.read_csv("need.csv")
    need_companies = df["user_name"].dropna().unique().tolist()

    # 已经爬过的公司名单
    crawled_companies = []
    if os.path.exists(RESULT_FILE) and os.path.getsize(RESULT_FILE) > 0:
        try:
            crawled_df = pd.read_csv(RESULT_FILE)
            if "公司" in crawled_df.columns:
                crawled_companies = crawled_df["公司"].dropna().unique().tolist()
            print(f"✅ 已有 {len(crawled_companies)} 条历史数据")
        except Exception as e:
            print(f"⚠️ 读取 {RESULT_FILE} 出错，将从头开始: {e}")

    # 取差集：需要爬取但还没爬过的
    companies = [c for c in need_companies if c not in crawled_companies]
    total_companies = len(companies)
    print(f"🚀 共 {len(need_companies)} 条，其中 {total_companies} 条未爬取，将开始爬取")

    if total_companies == 0:
        print("🎉 没有需要爬取的新公司")
        return

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=False,
            slow_mo=100
        )
        context = browser.new_context(
            user_agent=random.choice(UA_LIST),
            viewport={"width": random.randint(1366, 1920), "height": random.randint(768, 1080)},
            locale="zh-CN",
            timezone_id=random.choice(["Asia/Shanghai", "Asia/Hong_Kong", "Asia/Singapore"]),
            geolocation={"longitude": 116.4074, "latitude": 39.9042},  # 北京坐标
            permissions=["geolocation"]
        )
        page = context.new_page()

        # 尝试加载 cookie
        has_cookie = load_cookies(context)
        if has_cookie:
            page.goto("https://www.qcc.com/")
        else:
            page.goto("https://www.qcc.com/")
            print("⚠️ 请先登录企查查账号")

        print("⏸ 浏览器已启动，请手动完成登录（如需），准备好后按 Enter 开始爬取…")
        input()

        save_cookies(context)
        print("✅ 登录信息已保存，下次会自动加载")

        # ========= 开始爬取 =========
        for idx, company in enumerate(companies, 1):
            print(f"🔍 开始爬取 {idx}/{total_companies}: {company}")
            info = get_company_info(page, company)
            if info:
                # 追加写入文件
                new_row = pd.DataFrame([info])
                if os.path.exists(RESULT_FILE) and os.path.getsize(RESULT_FILE) > 0:
                    new_row.to_csv(RESULT_FILE, mode="a", header=False, index=False, encoding="utf-8-sig")
                else:
                    new_row.to_csv(RESULT_FILE, mode="w", header=True, index=False, encoding="utf-8-sig")
                print(f"✅ 已保存 {company}")

            # ========= 随机等待，降低被封概率 =========
            if idx % 100 == 0:
                print("😴 批量爬取后休息 1 分钟，降低风控")
                time.sleep(random.randint(30, 50))
            else:
                time.sleep(random.uniform(4, 8))

        browser.close()


if __name__ == "__main__":
    main()
