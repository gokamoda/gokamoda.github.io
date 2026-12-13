# Run with: JEKYLL_NO_BUNDLER_REQUIRE=true bundle exec ruby script/check-cv.rb
# Builds with the checked-in layouts/styles; no remote theme download is needed.
require 'tmpdir'
require 'jekyll'
require 'jekyll-include-cache'
require 'jekyll-paginate-v2'
require 'nokogiri'

Dir.mktmpdir('cv-check-') do |destination|
  config = Jekyll.configuration('source' => File.expand_path('..', __dir__), 'destination' => destination)
  config.delete('remote_theme')
  config['plugins'] = []
  site = Jekyll::Site.new(config)
  site.process
  owners = site.data['cv_education'] + %w[pubInternationalConferences pubDomesticConferences experiences pubPreprint].flat_map { |name| site.collections[name].docs.map(&:data) }
  expected_awards = owners.flat_map { |owner| owner['awards'] || [] }.reject { |award| award['include_in_awards'] == false }.size
  pages = {}
  { 'ja' => 'cv/index.html', 'en' => 'cv/en/index.html' }.each do |mode, path|
    html = Nokogiri::HTML(File.read(File.join(destination, path)))
    pages[mode] = html
    ids = html.css('[id]').map { |node| node['id'] }
    raise "Duplicate IDs in #{mode}" unless ids.uniq == ids
    awards = html.css('#cv-awards-list > li')
    raise "Missing/duplicated awards in #{mode}" unless awards.size == expected_awards
    dates = awards.map { |node| node['data-award-date'] }
    raise "Incorrect award ordering in #{mode}" unless dates == dates.sort.reverse
    awards.each do |award|
      raise "Blank award in #{mode}" if award.at_css('strong').text.strip.empty?
      target = award.at_css('.cv-awards__context')['href'].delete_prefix('#')
      raise "Broken source link #{target}" unless ids.include?(target)
      raise 'First-author-only award incorrectly included' if award.at_css('.award-recipient')
    end
    raise "Missing education in #{mode}" unless html.css('#education + ul > li').size == site.data['cv_education'].size
    entries = html.css('#experiences + div > ul > li')
    raise "Missing experiences in #{mode}" unless entries.size == site.collections['experiences'].docs.size
    raise "Empty experiences in #{mode}" if entries.any? { |entry| entry.at_css('strong').text.strip.empty? }
    raise "Missing current language in #{mode}" unless html.at_css("[data-cv-language='#{mode}'][aria-current='page']")
    raise "Incorrect document language in #{mode}" unless html.at_css('html')['lang'].start_with?(mode)
    raise 'Recipient annotation was lost' if html.css('.award-recipient').empty?
  end
  raise 'JA awards must use Japanese' unless pages['ja'].at_css('#cv-awards-list').text.include?('奨励賞')
  raise 'JA awards still show bilingual text' if pages['ja'].at_css('#cv-awards-list').text.include?('Encouragement Award')
  raise 'JA education still contains English labels' if pages['ja'].at_css('#education + ul').text.include?('Doctoral Student')
  raise 'JA education should link to the Japanese site' unless pages['ja'].at_css('#sokendai-doctoral a')['href'] == 'https://www.soken.ac.jp/'
  raise 'EN award names still contain Japanese' if pages['en'].css('#cv-awards-list strong').any? { |node| node.text.match?(/[\p{Hiragana}\p{Katakana}\p{Han}]/) }
  raise 'EN education still contains Japanese' if pages['en'].at_css('#education + ul').text.match?(/[\p{Hiragana}\p{Katakana}\p{Han}]/)
  %w[ja en].each do |mode|
    school = pages[mode].at_css('#cv-202302-chuo-research-guidance strong').text
    expected_school = mode == 'en' ? 'Gunma Prefectural Chuo Secondary School' : '群馬県立中央中等教育学校'
    raise "Incorrect school name in #{mode}" unless school.include?(expected_school)
    yans_link = pages[mode].at_css('#cv-202608-yans-kamoda .link-btn')
    raise 'YANS label should omit Program' unless yans_link.text.strip == 'YANS 2026'
    raise 'YANS link destination changed' unless yans_link['href'] == 'https://yans.anlp.jp/entry/yans2026program'
    paper_links = pages[mode].css('#cv-202403-nlp-kamoda .link-btn').map { |link| link.text.strip }
    raise "Incorrect paper label in #{mode}" unless paper_links.include?(mode == 'en' ? 'Paper' : '予稿')
  end
  site.collections['pubDomesticConferences'].docs.each do |publication|
    %w[ja en].each do |mode|
      node = pages[mode].at_css("#cv-#{File.basename(publication.path, '.md')}")
      raise "Missing localized conference name: #{publication.path}" unless node.text.include?(publication.data['proceedings_title'][mode])
    end
  end
  puts "CV checks passed: JA/EN, #{expected_awards} static awards each, source links, exclusions, ordering, education and experiences."
end
