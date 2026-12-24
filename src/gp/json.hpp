// A small JSON parser for untrusted input. Accepts what JSON.parse accepts, up to a nesting limit.
#pragma once
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace op {

struct Json {
  enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
  bool boolean = false;
  double num = 0;
  std::string str;
  std::vector<std::string> keys;  // of an object
  std::vector<Json> items;        // array elements, or object values in the order of keys

  static Json parse(const char* data, size_t size);

  const Json* find(const std::string& key) const {  // null if absent; like JS, the last duplicate wins
    if (type != OBJ) return nullptr;
    for (size_t i = keys.size(); i-- > 0;)
      if (keys[i] == key) return &items[i];
    return nullptr;
  }
  const Json& at(const std::string& key) const {
    const Json* j = find(key);
    if (!j) throw std::runtime_error("json: missing \"" + key + "\"");
    return *j;
  }
  double number() const {
    if (type != NUM) throw std::runtime_error("json: expected a number");
    return num;
  }
  const std::string& string() const {
    if (type != STR) throw std::runtime_error("json: expected a string");
    return str;
  }
  const std::vector<Json>& array() const {
    if (type != ARR) throw std::runtime_error("json: expected an array");
    return items;
  }
  int index(size_t count) const {  // an integer in [0, count)
    double v = number();
    if (!(v >= 0 && v < double(count) && v < 2147483647.0 && std::floor(v) == v)) throw std::runtime_error("json: index out of range");
    return int(v);
  }
};

class JsonParser {
  static constexpr int MAX_DEPTH = 128;
  const char *begin, *p, *end;

  [[noreturn]] void fail(const char* what) const {
    throw std::runtime_error("json: " + std::string(what) + " at byte " + std::to_string(p - begin));
  }
  bool digit() const { return p < end && *p >= '0' && *p <= '9'; }
  void space() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++; }
  bool eat(char c) {
    if (p >= end || *p != c) return false;
    p++;
    return true;
  }
  void word(const char* w) {
    for (; *w; w++) if (!eat(*w)) fail("unexpected character");
  }
  unsigned hex4() {
    unsigned v = 0;
    for (int i = 0; i < 4; i++, p++) {
      char c = p < end ? *p : 0;
      if (c >= '0' && c <= '9') v = v * 16 + unsigned(c - '0');
      else if (c >= 'a' && c <= 'f') v = v * 16 + unsigned(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v = v * 16 + unsigned(c - 'A' + 10);
      else fail("bad \\u escape");
    }
    return v;
  }
  void unicode(std::string& out) {
    unsigned c = hex4();
    if (c >= 0xD800 && c < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
      const char* back = p;
      p += 2;
      unsigned low = hex4();
      if (low >= 0xDC00 && low < 0xE000) c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
      else p = back;
    }
    if (c >= 0xD800 && c < 0xE000) c = 0xFFFD;  // a lone surrogate has no UTF-8 form
    if (c < 0x80) out += char(c);
    else if (c < 0x800) { out += char(0xC0 | c >> 6); out += char(0x80 | (c & 63)); }
    else if (c < 0x10000) { out += char(0xE0 | c >> 12); out += char(0x80 | (c >> 6 & 63)); out += char(0x80 | (c & 63)); }
    else { out += char(0xF0 | c >> 18); out += char(0x80 | (c >> 12 & 63)); out += char(0x80 | (c >> 6 & 63)); out += char(0x80 | (c & 63)); }
  }
  std::string text() {
    if (!eat('"')) fail("expected a string");
    std::string out;
    while (!eat('"')) {
      if (p >= end) fail("unterminated string");
      if (static_cast<unsigned char>(*p) < 0x20) fail("control character in string");
      if (*p != '\\') { out += *p++; continue; }
      if (++p >= end) fail("unterminated string");
      char c = *p++;
      switch (c) {
        case '"': case '\\': case '/': out += c; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': unicode(out); break;
        default: p--; fail("bad escape");
      }
    }
    return out;
  }
  double number() {
    const char* start = p;
    eat('-');
    if (!eat('0')) {
      if (!digit()) fail("unexpected character");
      while (digit()) p++;
    }
    if (eat('.')) {
      if (!digit()) fail("bad number");
      while (digit()) p++;
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
      p++;
      if (!eat('+')) eat('-');
      if (!digit()) fail("bad number");
      while (digit()) p++;
    }
    double v = 0;
#if defined(__cpp_lib_to_chars)
    if (std::from_chars(start, p, v).ec != std::errc()) fail("number out of range");
#else  // older libc++; correctly rounded too, but follows the C locale
    v = std::strtod(std::string(start, p).c_str(), nullptr);
    if (std::isinf(v)) fail("number out of range");
#endif
    return v;
  }
  Json value(int depth) {
    if (depth > MAX_DEPTH) fail("nested too deeply");
    space();
    if (p >= end) fail("unexpected end");
    Json j;
    if (*p == '{') {
      p++;
      j.type = Json::OBJ;
      space();
      if (eat('}')) return j;
      do {
        space();
        j.keys.push_back(text());
        space();
        if (!eat(':')) fail("expected ':'");
        j.items.push_back(value(depth + 1));
        space();
      } while (eat(','));
      if (!eat('}')) fail("expected ',' or '}'");
    } else if (*p == '[') {
      p++;
      j.type = Json::ARR;
      space();
      if (eat(']')) return j;
      do {
        j.items.push_back(value(depth + 1));
        space();
      } while (eat(','));
      if (!eat(']')) fail("expected ',' or ']'");
    } else if (*p == '"') { j.type = Json::STR; j.str = text(); }
    else if (*p == 't') { word("true"); j.type = Json::BOOL; j.boolean = true; }
    else if (*p == 'f') { word("false"); j.type = Json::BOOL; }
    else if (*p == 'n') word("null");
    else { j.type = Json::NUM; j.num = number(); }
    return j;
  }

 public:
  JsonParser(const char* data, size_t size) : begin(data), p(data), end(data + size) {}
  Json document() {
    Json j = value(0);
    space();
    if (p != end) fail("unexpected data after the document");
    return j;
  }
};

inline Json Json::parse(const char* data, size_t size) { return JsonParser(data, size).document(); }

}  // namespace op
