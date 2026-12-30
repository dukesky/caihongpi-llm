import pytest

from caihongpi import douban
from caihongpi.client import BudgetExceeded, Client
from conftest import FakeTransport

PRAISE = "你也太厉害了吧，这么早就能起床，以后做什么都会成功的"


def test_parse_pairs_dedupes_and_keeps_order():
    text = "Q:\t早起了\nA:\t真棒\nQ:\t早起了\nA:\t真棒\nQ:\t早起了\nA:\t厉害\n"
    assert douban.parse_pairs(text) == [("早起了", "真棒"), ("早起了", "厉害")]


@pytest.mark.parametrize("bad", ["男朋友为了一个事业编回老家啦。。。恭...", "求夸加我微信abc", "看图http://t.cn/x", "求夸", "😭😭😭😭"])
def test_unusable_titles_are_dropped(bad):
    assert douban.clean_title(bad) is None


def test_title_html_is_stripped():
    assert douban.clean_title("今天扔垃圾了<br/>求夸 &amp; 求抱") == "今天扔垃圾了 求夸 & 求抱"


@pytest.mark.parametrize("text", ["抑郁中，有人可以夸夸我吗", "被家里逼婚逼到想死", "不想活了"])
def test_crisis_is_detected(text):
    assert douban.is_crisis(text)


def test_everyday_complaint_is_not_crisis():
    assert not douban.is_crisis("早上六点起床，困死我了，求表扬")


def test_style_candidates_filter():
    pairs = [("今天早起了求表扬", PRAISE), ("今天早起了求表扬", PRAISE + "真的"), ("今天早起了求表扬", PRAISE + "呀"),
             ("今天跑步了求表扬", "棒"), ("抑郁好几年了求表扬", PRAISE), ("今天做饭了求表扬", PRAISE + "加微信聊")]
    assert douban.style_candidates(pairs) == [("今天早起了求表扬", PRAISE), ("今天早起了求表扬", PRAISE + "真的")]


def test_load_separates_crisis_titles(tmp_path, monkeypatch):
    p = tmp_path / "d.txt"
    p.write_text(f"Q:\t今天早起了求表扬\nA:\t{PRAISE}\nQ:\t抑郁好几年了求表扬\nA:\t{PRAISE}\n", "utf-8")
    monkeypatch.setattr(douban, "SHA256", douban.file_sha256(p))
    d = douban.load_douban(p)
    assert d.chat_titles == ["今天早起了求表扬"] and d.crisis_titles == ["抑郁好几年了求表扬"]
    assert d.style == [("今天早起了求表扬", PRAISE)]


def test_wrong_file_is_rejected(tmp_path):
    (tmp_path / "d.txt").write_text("Q:\t早\nA:\t好\n", "utf-8")
    with pytest.raises(ValueError, match="sha256"):
        douban.load_douban(tmp_path / "d.txt")


def test_rewrite_drops_copies_skips_and_failures(tmp_path):
    def reply(messages):
        said = messages[-1]["content"]
        if "垃圾" in said:
            return "刚把攒了三天的外卖盒清了，快夸我"
        if "跑步" in said:
            return "今天跑步五公里了，求表扬！"
        if "断网" in said:
            raise RuntimeError("断网")
        return "跳过"

    c = Client(tmp_path, 10, FakeTransport(reply))
    titles = ["今天我扔垃圾了，求夸", "今天跑步五公里了求表扬", "今天断网了求夸夸", "不合适的标题内容"]
    assert douban.rewrite_titles(c, "m", titles) == ["刚把攒了三天的外卖盒清了，快夸我"]


def test_copying_twelve_characters_is_caught():
    ex = ["肯定是鼠中教授级别，您看这后移的发际线，一看就博学多才"]
    assert douban.copies_example("你画的老鼠肯定是鼠中教授级别您看这后移的发际线", ex)
    assert not douban.copies_example("你这只老鼠一看就博学多才", ex)


def test_rewrite_does_not_hide_budget_stop(tmp_path):
    c = Client(tmp_path, 0, FakeTransport("好"))
    with pytest.raises(BudgetExceeded):
        douban.rewrite_titles(c, "m", ["今天早起了求表扬"])
