#include "fr_module/user_db.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "fr_module/recognizer.hpp"

namespace fs = std::filesystem;

namespace fr {

bool UserDatabase::load(const std::string& path) {
    users_.clear();
    if (!fs::exists(path)) return false;

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    char magic[4]{};
    ifs.read(magic, 4);
    const bool is_v2 = (std::strncmp(magic, "FDB2", 4) == 0);
    const bool is_v1 = (std::strncmp(magic, "FDB1", 4) == 0);
    if (!is_v2 && !is_v1) {
        std::cerr << "[Database] Ignoring unrecognized DB header in " << path << "\n";
        return false;
    }

    uint32_t num_users = 0;
    ifs.read(reinterpret_cast<char*>(&num_users), sizeof(num_users));
    if (!ifs || num_users > 100000) return false;

    for (uint32_t u = 0; u < num_users; ++u) {
        uint32_t name_len = 0;
        ifs.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
        if (!ifs || name_len == 0 || name_len > 4096) break;

        UserRecord rec;
        rec.identity.resize(name_len);
        ifs.read(rec.identity.data(), name_len);

        if (is_v2) {
            int32_t level = 1;
            ifs.read(reinterpret_cast<char*>(&level), sizeof(level));
            rec.auth_level = static_cast<int>(level);
        } else {
            rec.auth_level = 1;
        }

        uint32_t num_tpls = 0;
        ifs.read(reinterpret_cast<char*>(&num_tpls), sizeof(num_tpls));
        if (!ifs || num_tpls > 1024) break;

        rec.templates.assign(num_tpls, std::vector<float>(kEmbeddingDim));
        for (uint32_t k = 0; k < num_tpls; ++k) {
            ifs.read(reinterpret_cast<char*>(rec.templates[k].data()), kEmbeddingDim * sizeof(float));
        }
        if (ifs) {
            users_[rec.identity] = std::move(rec);
        }
    }

    std::cout << "[Database] Loaded " << users_.size() << " enrolled user(s) from " << path << ".\n";
    return true;
}

bool UserDatabase::save(const std::string& path) const {
    if (users_.empty()) {
        if (fs::exists(path)) fs::remove(path);
        return true;
    }

    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;

    ofs.write("FDB2", 4);
    uint32_t num_users = static_cast<uint32_t>(users_.size());
    ofs.write(reinterpret_cast<const char*>(&num_users), sizeof(num_users));

    for (const auto& [name, rec] : users_) {
        uint32_t name_len = static_cast<uint32_t>(name.size());
        ofs.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
        ofs.write(name.data(), name_len);

        int32_t level = static_cast<int32_t>(rec.auth_level);
        ofs.write(reinterpret_cast<const char*>(&level), sizeof(level));

        uint32_t num_tpls = static_cast<uint32_t>(rec.templates.size());
        ofs.write(reinterpret_cast<const char*>(&num_tpls), sizeof(num_tpls));
        for (const auto& v : rec.templates) {
            ofs.write(reinterpret_cast<const char*>(v.data()), kEmbeddingDim * sizeof(float));
        }
    }
    return static_cast<bool>(ofs);
}

int UserDatabase::upsert_user(const std::string& identity,
                              int auth_level,
                              const std::vector<std::vector<float>>& new_templates,
                              int max_templates) {
    auto& rec = users_[identity];
    rec.identity = identity;
    rec.auth_level = auth_level;
    for (const auto& t : new_templates) {
        rec.templates.push_back(t);
    }
    if (max_templates > 0 && static_cast<int>(rec.templates.size()) > max_templates) {
        rec.templates.erase(rec.templates.begin(),
                            rec.templates.begin() + (rec.templates.size() - max_templates));
    }
    return static_cast<int>(rec.templates.size());
}

bool UserDatabase::remove_user(const std::string& identity) {
    return users_.erase(identity) > 0;
}

void UserDatabase::clear() {
    users_.clear();
}

MatchResult UserDatabase::match(const std::vector<float>& embedding, float similarity_thresh) const {
    MatchResult best;
    for (const auto& [name, rec] : users_) {
        float sim = EdgeFaceONNX::compute_template_similarity(embedding, rec.templates);
        if (sim > best.similarity) {
            best.similarity = sim;
            if (sim >= similarity_thresh) {
                best.matched = true;
                best.identity = rec.identity;
                best.auth_level = rec.auth_level;
            } else {
                best.matched = false;
                best.identity.clear();
                best.auth_level = 0;
            }
        }
    }
    return best;
}

std::vector<std::pair<std::string, int>> UserDatabase::list_users() const {
    std::vector<std::pair<std::string, int>> out;
    out.reserve(users_.size());
    for (const auto& [name, rec] : users_) {
        out.emplace_back(name, rec.auth_level);
    }
    return out;
}

}  // namespace fr
