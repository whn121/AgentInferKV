#pragma once
// 文档检索：切块 + BM25。rag_server 和 agent_server 共用，避免各抄一份。

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace docsearch
{
    namespace fs = std::filesystem;

    struct Chunk
    {
        std::string source;
        std::string text;
        std::unordered_map<std::string, int> tf;
        int len = 0;
    };

    // 中文按字符二元组切，英文按单词切。不引分词库。
    inline void Tokenize(const std::string& s, std::vector<std::string>& out)
    {
        std::string ascii, prev;
        auto flush = [&] {
            if (!ascii.empty())
            {
                std::transform(ascii.begin(), ascii.end(), ascii.begin(), ::tolower);
                out.push_back(ascii);
                ascii.clear();
            }
        };
        for (std::size_t i = 0; i < s.size();)
        {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80)
            {
                if (std::isalnum(c)) ascii += static_cast<char>(c); else flush();
                prev.clear(); ++i; continue;
            }
            flush();
            const std::size_t n = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : 2;
            if (i + n > s.size()) break;
            const std::string ch = s.substr(i, n);
            if (!prev.empty()) out.push_back(prev + ch);
            prev = ch;
            i += n;
        }
        flush();
    }

    // 这些文档是笔记/评测记录，进了索引会把正经文档挤掉
    inline bool SkipFile(const std::string& n)
    {
        static const char* kSkip[] = {"面试", "学习计划", "代码走读", "从零理解",
                                      "岗位知识地图", "可投岗位", "面试准备总纲", "rag_demo", "agent_demo"};
        for (const char* k : kSkip)
            if (n.find(k) != std::string::npos) return true;
        return false;
    }

    class Retriever
    {
    public:
        void LoadDir(const std::string& dir)
        {
            for (auto& e : fs::directory_iterator(dir))
            {
                if (!e.is_regular_file() || e.path().extension() != ".md") continue;
                if (SkipFile(e.path().filename().string())) continue;
                LoadFile(e.path().string());
            }
            Build();
            std::fprintf(stderr, "[retriever] %zu chunks\n", chunks_.size());
        }

        std::vector<std::pair<int, double>> Search(const std::string& q, int k) const
        {
            std::vector<std::string> toks;
            Tokenize(q, toks);
            // 虚词二元组到处都有，留着只会稀释关键词
            static const std::vector<std::string> stop = {"的是", "是什", "什么", "多少", "为什", "怎么", "如何"};
            toks.erase(std::remove_if(toks.begin(), toks.end(),
                       [&](const std::string& t) {
                           return std::find(stop.begin(), stop.end(), t) != stop.end();
                       }), toks.end());

            std::vector<std::pair<int, double>> out;
            for (std::size_t i = 0; i < chunks_.size(); ++i)
            {
                double sc = 0;
                const auto& c = chunks_[i];
                for (auto& t : toks)
                {
                    auto it = c.tf.find(t);
                    if (it == c.tf.end()) continue;
                    const double idf = std::log(1.0 + (N_ - DF(t) + 0.5) / (DF(t) + 0.5));
                    const double tf = it->second;
                    sc += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * c.len / avg_));
                }
                if (sc > 0) out.emplace_back(static_cast<int>(i), sc);
            }
            std::sort(out.begin(), out.end(), [](auto& a, auto& b) { return a.second > b.second; });
            if (static_cast<int>(out.size()) > k) out.resize(static_cast<std::size_t>(k));
            return out;
        }

        const Chunk& At(int i) const { return chunks_[static_cast<std::size_t>(i)]; }

    private:
        void LoadFile(const std::string& path)
        {
            std::ifstream in(path);
            if (!in) return;
            std::stringstream ss; ss << in.rdbuf();
            const std::string name = fs::path(path).filename().string();

            std::string para, line;
            std::stringstream ls(ss.str());
            auto push = [&] {
                for (std::size_t s = 0; s < para.size(); s += 250)
                {
                    const std::string body = para.substr(s, 250);
                    if (body.size() < 40) continue;
                    Chunk c;
                    c.source = name;
                    c.text = "[" + name + "] " + body;   // 带上出处，短查询才匹配得上
                    std::vector<std::string> toks;
                    Tokenize(c.text, toks);
                    c.len = static_cast<int>(toks.size());
                    for (auto& t : toks) c.tf[t]++;
                    if (c.len) chunks_.push_back(std::move(c));
                }
                para.clear();
            };
            while (std::getline(ls, line))
            {
                if (line.empty()) { push(); continue; }
                para += line; para += '\n';
            }
            push();
        }

        void Build()
        {
            double total = 0;
            for (auto& c : chunks_)
            {
                total += c.len;
                for (auto& kv : c.tf) df_[kv.first]++;
            }
            avg_ = chunks_.empty() ? 1.0 : total / static_cast<double>(chunks_.size());
            N_ = static_cast<double>(chunks_.size());
        }

        double DF(const std::string& t) const
        {
            auto it = df_.find(t);
            return it == df_.end() ? 0.0 : static_cast<double>(it->second);
        }

        std::vector<Chunk> chunks_;
        std::unordered_map<std::string, int> df_;
        double avg_ = 1.0, N_ = 0.0;
    };
}  // namespace docsearch
