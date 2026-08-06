"""
Does lexical retrieval degrade across languages, or stop working?

The package says it stops: "the Russian word for 'memory' shares not one
character with it, so the failure is total rather than gradual." That is
reasoning, not a measurement, and it is the one claim in byheart marked
**untested** — while being the claim that decides whether a vector index is
needed at all. A dense retriever was already written, measured (cosine 0.745
against BM25's 0.832 on evidence recall) and removed; if it earns its way back
in, this is the ground it does it on.

The design is one variable. Same corpus, same questions, same gold passages,
same top-k — only the **language of the query** changes. Recall is paired
question by question and tested with a sign test, because at this size an
unpaired comparison could not separate anything under about eighteen points.

Translations are mine and are part of the instrument: a bad translation would
depress the Russian arm for a reason that has nothing to do with retrieval, so
they are kept literal and are listed here to be argued with rather than hidden
in a data file.

    python eval/run_crosslingual.py
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bench import paired                                  # noqa: E402
from yait_byheart.knowledge import Knowledge              # noqa: E402

STORE = HERE / "data" / "rfc.db"
QUESTIONS = HERE / "data" / "rfc_questions.json"

# English question → Russian, literal. Keyed by the English text so a change
# to the frozen set cannot silently pair the wrong two.
RU = {
    "Which HTTP status code indicates that the request content is larger than "
    "the server is willing to process, in the current HTTP semantics "
    "specification?":
        "Какой код состояния HTTP означает, что тело запроса больше, чем "
        "сервер готов обработать, в текущей спецификации семантики HTTP?",
    "What is the maximum length of a single label in a domain name?":
        "Какова максимальная длина одной метки в доменном имени?",
    "Which HTTP status code was introduced for a request whose header fields "
    "are too large?":
        "Какой код состояния HTTP введён для запроса, у которого слишком "
        "велики поля заголовка?",
    "In TLS 1.3, which cipher suites must an implementation support?":
        "Какие наборы шифров обязана поддерживать реализация TLS 1.3?",
    "What is the maximum total length of a domain name, encoded?":
        "Какова максимальная общая длина доменного имени в закодированном виде?",
    "In an HTTP URL, which port is assumed when none is given?":
        "Какой порт подразумевается в HTTP-адресе, если он не указан?",
    "Which service port is assigned to SMTP?":
        "Какой служебный порт назначен протоколу SMTP?",
    "If an upper-layer protocol does not choose a time-to-live for multicast "
    "IP datagrams, what should it default to?":
        "Если протокол верхнего уровня не задаёт время жизни для "
        "многоадресных IP-датаграмм, каким оно должно быть по умолчанию?",
    "What is the longest a MIME encoded-word may be, counting charset, "
    "encoding and delimiters?":
        "Какова наибольшая допустимая длина закодированного слова MIME с "
        "учётом кодировки, способа кодирования и разделителей?",
    "Which status code says the server is satisfying a range request by "
    "sending part of the representation?":
        "Какой код состояния сообщает, что сервер выполняет запрос диапазона "
        "и передаёт часть представления?",
    "What minimum buffer size must a protocol allow for a language tag?":
        "Какой минимальный размер буфера протокол обязан предусмотреть для "
        "языкового тега?",
    "How many host addresses does a class C network hold, and how many a "
    "class B?":
        "Сколько адресов узлов вмещает сеть класса C и сколько — класса B?",
    "When a message carries no Content-Type header field, which content type "
    "is assumed?":
        "Какой тип содержимого подразумевается, если в сообщении нет поля "
        "заголовка Content-Type?",
    "Which nonce length should an AEAD implementation support?":
        "Какую длину одноразового числа должна поддерживать реализация AEAD?",
    "In an LDAP object class definition, which kind applies when none is "
    "stated?":
        "Какой вид применяется в определении класса объектов LDAP, если он "
        "не указан?",
    "What retransmission timer does the EAP specification suggest?":
        "Какой таймер повторной передачи рекомендует спецификация EAP?",
    "In the DS record wire format, which digest algorithm does value 1 "
    "denote?":
        "Какой алгоритм свёртки обозначает значение 1 в проводном формате "
        "записи DS?",
    "How is an unknown complete length written in a Content-Range header "
    "field?":
        "Как записывается неизвестная полная длина в поле заголовка "
        "Content-Range?",
    "In the gzip header, what default value is given to the OS field?":
        "Какое значение по умолчанию присваивается полю OS в заголовке gzip?",
    "How long must a header-field registration template be left for "
    "discussion before it goes to IANA?":
        "Сколько времени шаблон регистрации поля заголовка должен быть "
        "оставлен на обсуждение, прежде чем уйти в IANA?",
    "What is the default value of the version parameter for the "
    "application/pkix-cert media type?":
        "Каково значение по умолчанию параметра version для типа "
        "application/pkix-cert?",
}


def recall(found, gold) -> float:
    return len(set(found) & set(gold)) / len(gold) if gold else 0.0


def main() -> None:
    data = json.loads(QUESTIONS.read_text())
    pool = data["dev"] + data["holdout"]
    # Only questions with a translation, and only the local class: a multihop
    # question already fails in English, so it cannot show a language effect.
    qs = [q for q in pool if q["class"] == "local" and q["question"] in RU]
    print(f"set {data['hash']}  ·  {len(qs)} local questions, both languages\n")

    store = Knowledge(STORE)
    en, ru = {}, {}
    for q in qs:
        en[q["id"]] = recall([h["source"] for h in store.search(q["question"], k=10)],
                             q["evidence"])
        ru[q["id"]] = recall([h["source"] for h in store.search(RU[q["question"]], k=10)],
                             q["evidence"])

    print(f"  {'arm':<12}{'recall':>9}{'solved':>9}")
    for name, scores in (("English", en), ("Russian", ru)):
        v = list(scores.values())
        print(f"  {name:<12}{statistics.mean(v):>9.3f}"
              f"{sum(1 for x in v if x >= 1.0)/len(v):>9.1%}")

    paired({k: v >= 1.0 for k, v in en.items()},
           {k: v >= 1.0 for k, v in ru.items()},
           names=("en", "ru"))

    hits = [q for q in qs if ru[q["id"]] > 0]
    print(f"\nRussian queries that found anything at all: {len(hits)}/{len(qs)}")
    for q in hits[:5]:
        print(f"   {q['id']}  {RU[q['question']][:64]}…")
    print("\nWhat this decides: a corpus and a query in different languages is "
          "the one\ncase where no amount of lexical tuning helps, and the only "
          "argument that has\nsurvived contact with a number for adding a "
          "vector index.")


if __name__ == "__main__":
    main()
