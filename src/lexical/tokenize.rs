use unicode_normalization::UnicodeNormalization;

/// Normalize equivalent labels without losing punctuation, e.g. C++ and C#.
pub fn canonical(s: &str) -> String {
    if s.is_ascii()
        && !s.as_bytes().windows(2).any(|v| v == b"  ")
        && !s.bytes().any(|b| b.is_ascii_whitespace() && b != b' ')
    {
        return s.trim().to_ascii_lowercase();
    }
    let mut out = String::with_capacity(s.len());
    let mut space = false;
    for c in s.nfkc().flat_map(char::to_lowercase) {
        if c.is_whitespace() {
            space = !out.is_empty();
        } else {
            if space {
                out.push(' ');
                space = false;
            }
            out.push(c);
        }
    }
    out
}

/// Keep concept IDs stable because these values are persisted.
fn concept(word: &str) -> Option<u16> {
    Some(match word {
        "会议" | "开会" | "例会" | "meeting" | "meetings" => 1,
        "医生" | "大夫" | "doctor" | "doctors" | "physician" => 2,
        "医院" | "hospital" | "hospitals" => 3,
        "生日" | "诞辰" | "birthday" | "birthdays" => 4,
        "航班" | "飞机" | "机票" | "flight" | "flights" | "airfare" => 5,
        "住宿" | "酒店" | "宾馆" | "旅馆" | "hotel" | "hotels" => 6,
        "高铁" | "火车" | "列车" | "train" | "trains" => 7,
        "打车" | "taxi" | "cab" => 8,
        "汽车" | "轿车" | "car" | "cars" | "automobile" => 9,
        "电脑" | "computer" | "computers" | "pc" => 10,
        "手机" | "电话" | "phone" | "smartphone" => 11,
        "邮件" | "电邮" | "email" | "emails" | "mail" => 12,
        "文件" | "文档" | "file" | "files" | "document" | "documents" => 13,
        "合同" | "合约" | "contract" | "contracts" => 14,
        "发票" | "invoice" | "invoices" => 15,
        "报销" | "reimburse" | "reimbursement" | "reimbursements" => 16,
        "付款" | "支付" | "payment" | "payments" | "pay" => 17,
        "退款" | "退钱" | "refund" | "refunds" => 18,
        "薪资" | "薪水" | "工资" | "salary" | "wages" => 19,
        "预算" | "budget" | "budgets" => 20,
        "计划" | "规划" | "plan" | "plans" | "planning" => 21,
        "项目" | "project" | "projects" => 22,
        "日程" | "行程" | "schedule" | "agenda" => 23,
        "到期" | "截止" | "期限" | "deadline" | "deadlines" => 24,
        "出差" | "公差" => 25,
        "旅行" | "旅游" | "出游" | "travel" | "trip" => 26,
        "餐厅" | "饭店" | "餐馆" | "restaurant" | "restaurants" => 27,
        "晚餐" | "晚饭" | "dinner" | "supper" => 28,
        "午餐" | "午饭" | "lunch" => 29,
        "早餐" | "早饭" | "breakfast" => 30,
        "运动" | "锻炼" | "健身" | "exercise" | "workout" => 31,
        "购买" | "买入" | "购入" | "buy" | "bought" | "purchase" | "purchased" => 32,
        "预订" | "预定" | "预约" | "booking" | "reservation" => 33,
        "取消" | "撤销" | "cancel" | "cancelled" | "canceled" => 34,
        "修改" | "更改" | "改动" | "edit" | "modify" => 35,
        "修复" | "修正" | "fix" | "fixed" => 36,
        "错误" | "故障" | "缺陷" | "报错" | "error" | "errors" | "bug" | "bugs" => 37,
        "检索" | "搜索" | "查找" | "搜寻" | "search" | "retrieval" => 38,
        "笔记" | "记录" | "note" | "notes" => 39,
        "地址" | "地点" | "位置" | "address" | "location" => 40,
        "照片" | "相片" | "图片" | "photo" | "photos" | "picture" | "image" => 41,
        "客户" | "顾客" | "client" | "clients" | "customer" | "customers" => 42,
        "朋友" | "好友" | "friend" | "friends" => 43,
        "父亲" | "爸爸" | "father" | "dad" => 44,
        "母亲" | "妈妈" | "mother" | "mom" | "mum" => 45,
        "密码" | "口令" | "password" | "passcode" => 46,
        "账户" | "账号" | "帐号" | "account" => 47,
        "速度" | "速率" | "speed" => 48,
        "内存" | "ram" => 49,
        "记忆" | "回忆" | "memory" | "memories" => 50,
        "向量" | "vector" | "vectors" | "embedding" | "embeddings" => 51,
        "语义" | "semantic" | "semantics" => 52,
        "线索" | "clue" | "clues" | "cue" | "cues" => 53,
        "索引" | "index" | "indexes" | "indices" => 54,
        "缓存" | "快取" | "cache" => 55,
        "发布" | "上线" | "release" | "released" => 56,
        "部署" | "deployment" | "deploy" | "deployed" => 57,
        "任务" | "待办" | "task" | "tasks" | "todo" => 58,
        "训练" | "培训" | "training" => 59,
        "代码" | "源码" | "code" => 60,
        // Event families are distinct from general topics. Keep opposites
        // separate: a damaged object and a lost object call for different help.
        "丢失" | "弄丢" | "遗失" | "丢了" | "遗落" | "挂失" | "lost" | "misplaced" => {
            61
        }
        "摔坏" | "损坏" | "破损" | "坏了" | "损毁" | "broken" | "damaged" => 62,
        "延期" | "推迟" | "延后" | "后推" | "延迟" | "postpone" | "postponed" | "delayed" => {
            63
        }
        "提前" | "提早" | "earlier" => 64,
        "去程" | "outbound" => 65,
        "返程" | "回程" | "返航" | "inbound" => 66,
        "补办" | "补发" | "补领" | "重领" | "reissue" | "reissued" => 67,
        "维修" | "修理" | "修好" | "repair" | "repaired" => 68,
        "归还" | "还书" | "还掉" | "returned" => 69,
        _ => return None,
    })
}

pub(super) fn event(code: u16) -> bool {
    matches!(code, 61..=69 | 161..=169)
}

// Literal, immediately preceding negation only. A negated event must not
// receive the same expansion credit as a positive assertion of that event.
fn polarity(text: &str, start: usize, code: u16) -> u16 {
    if !event(code) {
        return code;
    }
    let prefix = text[..start].trim_end();
    if [
        "没", "未", "不", "没有", "不是", "并非", "无需", "不曾", "未曾", " not", " never",
    ]
    .iter()
    .any(|s| prefix.ends_with(s))
        || matches!(prefix, "not" | "never")
    {
        code + 100
    } else {
        code
    }
}

fn cjk(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff
        | 0x20000..=0x2fa1f | 0x30000..=0x323af | 0x3040..=0x30ff | 0xac00..=0xd7af)
}

fn word_char(c: char) -> bool {
    c.is_alphanumeric() && !cjk(c)
}

fn separator(c: char) -> bool {
    matches!(c, '-' | '_' | '.' | '@' | '/' | ':' | '\'' | '&')
}

fn particle(c: char) -> bool {
    matches!(
        c,
        '的' | '了' | '吗' | '是' | '在' | '和' | '与' | '我' | '啊' | '呢'
    )
}

#[derive(Clone, Copy)]
pub(super) enum Key<'a> {
    Word(&'a str),
    Pair(u32, u32),
    Concept(u16),
}

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Word,
    Char,
    ChinesePair,
    Phrase,
    Compound,
    Part,
    Particle,
    Concept,
    Common,
}

impl Kind {
    pub(super) fn boost(self) -> f32 {
        match self {
            Self::Word => 1.0,
            Self::Char => 0.18,
            Self::ChinesePair => 1.40,
            Self::Phrase => 0.75,
            Self::Compound => 1.65,
            Self::Part | Self::Particle => 0.0,
            Self::Concept => 1.50,
            Self::Common => 0.06,
        }
    }
}

fn word_kind(word: &str, compound: bool) -> Kind {
    if compound {
        Kind::Compound
    } else if matches!(
        word,
        "how"
            | "when"
            | "why"
            | "what"
            | "where"
            | "is"
            | "are"
            | "was"
            | "were"
            | "the"
            | "a"
            | "an"
            | "to"
            | "of"
            | "in"
            | "for"
            | "or"
            | "and"
            | "on"
            | "at"
            | "it"
            | "my"
            | "i"
            | "with"
            | "by"
    ) {
        Kind::Common
    } else {
        Kind::Word
    }
}

/// Visit tokens once, returning the BM25 document length in original units.
/// A missing dictionary entry breaks adjacency rather than joining its neighbors.
pub(super) fn visit<'a>(
    s: &'a str,
    expand: bool,
    mut lookup: impl FnMut(Key<'a>, Kind) -> Option<u32>,
) -> u32 {
    let mut iter = s.char_indices().peekable();
    let mut prev_char: Option<(usize, Option<u32>, bool)> = None;
    let mut prev_word: Option<u32> = None;
    let mut last_event = None;
    let mut len = 0;
    while let Some((start, c)) = iter.next() {
        if cjk(c) {
            len += 1;
            prev_word = None;
            let end = start + c.len_utf8();
            let word = &s[start..end];
            let kind = if prev_char.is_some() || iter.peek().is_some_and(|&(_, v)| cjk(v)) {
                if particle(c) {
                    Kind::Particle
                } else {
                    Kind::Char
                }
            } else if particle(c) {
                Kind::Common
            } else {
                Kind::Word
            };
            let id = lookup(Key::Word(word), kind);
            if let Some((last_start, last, weak)) = prev_char {
                if let (Some(last), Some(id)) = (last, id) {
                    let kind = if weak || particle(c) {
                        Kind::Common
                    } else {
                        Kind::ChinesePair
                    };
                    lookup(Key::Pair(last, id), kind);
                }
                if expand && let Some(alias) = concept(&s[last_start..end]) {
                    // The overlapping bigrams in 弄丢了 and 摔坏了 denote
                    // the same event. Count it once, using its first prefix.
                    if last_event != Some((start, alias)) {
                        lookup(Key::Concept(polarity(s, last_start, alias)), Kind::Concept);
                    }
                    if event(alias) {
                        last_event = Some((end, alias));
                    }
                }
            }
            // Preserve the previous byte boundary even when its surface is OOV.
            prev_char = Some((start, id, particle(c)));
            continue;
        }
        prev_char = None;
        if !word_char(c) {
            if !c.is_whitespace() {
                prev_word = None;
            }
            continue;
        }
        len += 1;
        let mut compound = false;
        while let Some(&(_, next)) = iter.peek() {
            if word_char(next) {
                iter.next();
            } else if separator(next) && iter.clone().nth(1).is_some_and(|(_, a)| word_char(a)) {
                iter.next();
                compound = true;
            } else if matches!(next, '+' | '#') {
                compound = true;
                iter.next();
                if next == '+' && iter.peek().is_some_and(|&(_, v)| v == '+') {
                    iter.next();
                }
                break;
            } else {
                break;
            }
        }
        let end = iter.peek().map_or(s.len(), |v| v.0);
        let word = &s[start..end];
        let kind = word_kind(word, compound);
        let id = lookup(Key::Word(word), kind);
        if !matches!(kind, Kind::Common)
            && let (Some(a), Some(b)) = (prev_word, id)
        {
            lookup(Key::Pair(a, b), Kind::Phrase);
        }
        prev_word = if matches!(kind, Kind::Common) {
            None
        } else {
            id
        };
        if expand && let Some(alias) = concept(word) {
            lookup(Key::Concept(polarity(s, start, alias)), Kind::Concept);
        }
        if compound && !word.ends_with(['+', '#']) {
            for part in word.split(separator).filter(|v| !v.is_empty()) {
                lookup(Key::Word(part), Kind::Part);
            }
        }
    }
    len
}
