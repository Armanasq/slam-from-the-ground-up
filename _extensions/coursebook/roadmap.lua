local roman = { "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX" }

local function read_document(path)
  local full = pandoc.path.join({ quarto.project.directory, path })
  local file = io.open(full, "r")
  if not file then error("roadmap: cannot read " .. full) end
  local text = file:read("a")
  file:close()
  return pandoc.read(text, "markdown")
end

local function chapter_info(path)
  local doc = read_document(path)
  local description = doc.meta.description and pandoc.Inlines(doc.meta.description) or nil
  if doc.meta.title then return pandoc.Inlines(doc.meta.title), false, description end
  for _, block in ipairs(doc.blocks) do
    if block.t == "Header" and block.level == 1 then return block.content, block.classes:includes("unnumbered"), description end
  end
  error("roadmap: no title in " .. path)
end

local function is_part(entry)
  return pandoc.utils.type(entry) == "table" and entry.part ~= nil
end

local function book_structure(meta)
  if not meta.book or not meta.book.chapters then error("roadmap: book.chapters is missing from the project metadata") end
  local groups, number, letter = {}, 0, 0
  local function add(group, entry, appendix)
    local path = pandoc.utils.stringify(entry)
    local title, unnumbered, description = chapter_info(path)
    local label = ""
    if appendix then
      letter = letter + 1
      label = string.char(64 + letter)
    elseif not unnumbered then
      number = number + 1
      label = tostring(number)
    end
    table.insert(group.chapters, { path = path, title = title, label = label, description = description })
  end
  local loose = { chapters = {} }
  for _, entry in ipairs(meta.book.chapters) do
    if is_part(entry) then
      local title = entry.part
      if pandoc.utils.stringify(title):match("%.qmd$") then title = chapter_info(pandoc.utils.stringify(title)) end
      local group = { title = pandoc.Inlines(title), chapters = {} }
      table.insert(groups, group)
      for _, chapter in ipairs(entry.chapters or {}) do add(group, chapter, false) end
    else
      local _, unnumbered = chapter_info(pandoc.utils.stringify(entry))
      if not unnumbered then add(loose, entry, false) end
    end
  end
  if #loose.chapters > 0 then table.insert(groups, 1, loose) end
  if meta.book.appendices then
    local group = { appendix = true, chapters = {} }
    for _, entry in ipairs(meta.book.appendices) do
      if is_part(entry) then
        for _, chapter in ipairs(entry.chapters or {}) do add(group, chapter, true) end
      else
        add(group, entry, true)
      end
    end
    if #group.chapters > 0 then table.insert(groups, group) end
  end
  return groups
end

local function count(groups, what)
  local total = 0
  for _, group in ipairs(groups) do
    if not group.appendix then
      if what == "chapters" then total = total + #group.chapters elseif group.title then total = total + 1 end
    end
  end
  return total
end

local function relative_link(path)
  local from = pandoc.path.directory(quarto.doc.input_file)
  return pandoc.path.make_relative(pandoc.path.join({ quarto.project.directory, path }), from)
end

local function render(groups, meta)
  local notes = meta.roadmap or {}
  local parts, index = {}, 0
  for _, group in ipairs(groups) do
    local head = {}
    if group.appendix then
      head = { pandoc.Span(pandoc.Str("Appendices"), { class = "cb-part-label" }) }
    elseif group.title then
      index = index + 1
      if not roman[index] then error("roadmap: more parts than numerals") end
      head = { pandoc.Span(pandoc.Str("Part " .. roman[index]), { class = "cb-part-label" }), pandoc.Space(), pandoc.Span(group.title, { class = "cb-part-title" }) }
      local note = notes[pandoc.utils.stringify(group.title)]
      if note then
        table.insert(head, pandoc.Space())
        table.insert(head, pandoc.Span(pandoc.Inlines(note), { class = "cb-part-note" }))
      end
    end
    local items = {}
    for _, chapter in ipairs(group.chapters) do
      local content = { pandoc.Span(pandoc.Str(chapter.label), { class = "cb-ch-n" }), pandoc.Space(), pandoc.Span(chapter.title, { class = "cb-ch-title" }) }
      if chapter.description then
        table.insert(content, pandoc.Space())
        table.insert(content, pandoc.Span(chapter.description, { class = "cb-ch-note" }))
      end
      table.insert(items, { pandoc.Plain({ pandoc.Link(content, relative_link(chapter.path)) }) })
    end
    local classes = group.appendix and "cb-part cb-appendix" or "cb-part"
    table.insert(parts, pandoc.Div({ pandoc.Div({ pandoc.Plain(head) }, { class = "cb-part-head" }), pandoc.BulletList(items) }, { class = classes }))
  end
  return pandoc.Div(parts, { class = "cb-roadmap" })
end

return {
  ["roadmap"] = function(args, kwargs, meta)
    local groups = book_structure(meta)
    local what = args[1] and pandoc.utils.stringify(args[1]) or "map"
    if what == "chapters" or what == "parts" then return pandoc.Str(tostring(count(groups, what))) end
    if what == "map" then return render(groups, meta) end
    error("roadmap: unknown argument " .. what)
  end
}
