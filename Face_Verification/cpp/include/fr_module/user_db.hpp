#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "fr_module/types.hpp"

namespace fr {

struct MatchResult {
    bool matched = false;
    std::string identity;
    int auth_level = 0;
    float similarity = 0.0f;
};

class UserDatabase {
public:
    static constexpr size_t kEmbeddingDim = 512;

    bool load(const std::string& path);
    bool save(const std::string& path) const;

    int upsert_user(const std::string& identity,
                    int auth_level,
                    const std::vector<std::vector<float>>& new_templates,
                    int max_templates);

    bool remove_user(const std::string& identity);
    void clear();

    MatchResult match(const std::vector<float>& embedding, float similarity_thresh) const;
    std::vector<std::pair<std::string, int>> list_users() const;
    size_t size() const { return users_.size(); }

private:
    std::map<std::string, UserRecord> users_;
};

}  // namespace fr

